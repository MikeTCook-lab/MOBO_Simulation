"""MOBO pipeline for real nanoprecipitation experiments.

Run once per round:
    python mobo_pipeline.py --config mobo_config.json --results results.csv --out suggestions.csv

1. Checks the config and every row of the results CSV with pydantic, reporting all problems at once.
2. Fits one Gaussian process per endpoint, using only the rows where that endpoint was measured
   (a blank endpoint is skipped for that endpoint only).
3. Suggests the next batch with qLogNEHVI. Candidates are every polymer / concentration level, each with
   200 evenly spread stirrer speed and flow rate settings; all are scored once and the batch is chosen
   from the best 300.
4. Writes the suggestions, with predicted endpoints, to a CSV for the lab.

Rows with both endpoints blank are treated as experiments in progress, so similar ones aren't suggested again.
If there are no results yet, the first batch is chosen by k-means over the allowed formulation space.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, field_validator, model_validator

INPUTS = ["polymer", "conc_mg_ml", "stirrer_rpm", "flow_ml_min"]
ENDPOINTS = ["size_nm", "ee_pct"]
tkwargs = {"dtype": torch.double}


# ---- Settings -----------------------------------------------------------------

class Range(BaseModel):
    min: float
    max: float

    @model_validator(mode="after")
    def min_below_max(self):
        if self.min >= self.max:
            raise ValueError(f"min ({self.min}) must be below max ({self.max})")
        return self


class Objective(BaseModel):
    direction: Literal["minimise", "maximise"]
    ref: float   # reference point: the worst value still worth having


class Config(BaseModel):
    polymers: list[str] = Field(min_length=1)
    concentrations: list[float] = Field(min_length=1)
    stirrer_rpm: Range
    flow_ml_min: Range
    objectives: dict[Literal["size_nm", "ee_pct"], Objective]
    batch_size: int = Field(default=10, ge=1)
    seed: int = 0

    @field_validator("polymers")
    @classmethod
    def unique_polymers(cls, v):
        if len(set(v)) != len(v):
            raise ValueError("polymers must not repeat")
        return v

    @field_validator("concentrations")
    @classmethod
    def valid_concentrations(cls, v):
        if any(c <= 0 for c in v):
            raise ValueError("concentrations must be positive")
        if len(set(v)) != len(v):
            raise ValueError("concentrations must not repeat")
        return sorted(v)

    @model_validator(mode="after")
    def check_ranges_and_objectives(self):
        if self.stirrer_rpm.min <= 0 or self.flow_ml_min.min <= 0:
            raise ValueError("stirrer_rpm and flow_ml_min ranges must be above zero")
        missing = set(ENDPOINTS) - set(self.objectives)
        if missing:
            raise ValueError(f"objectives missing for: {sorted(missing)}")
        return self


def load_config(path) -> Config:
    return Config.model_validate(json.loads(Path(path).read_text()))


# ---- Results --------------------------------------------------------------------

class Experiment(BaseModel):
    """One row of the results CSV. Extra columns (e.g. notes, batch IDs) are ignored."""
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    polymer: str
    conc_mg_ml: float
    stirrer_rpm: float
    flow_ml_min: float
    size_nm: Optional[float] = Field(default=None, gt=0)
    ee_pct: Optional[float] = Field(default=None, ge=0, le=100)
    round: Optional[int] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def within_design_space(self, info: ValidationInfo):
        cfg: Config = info.context["config"]
        problems = []
        if self.polymer not in cfg.polymers:
            problems.append(f"polymer '{self.polymer}' is not one of {cfg.polymers}")
        if not np.isclose(self.conc_mg_ml, cfg.concentrations).any():
            problems.append(f"conc_mg_ml {self.conc_mg_ml} is not one of {cfg.concentrations}")
        for name in ["stirrer_rpm", "flow_ml_min"]:
            value, rng = getattr(self, name), getattr(cfg, name)
            if not rng.min <= value <= rng.max:
                problems.append(f"{name} {value} is outside {rng.min}-{rng.max}")
        if problems:
            raise ValueError("; ".join(problems))
        return self


class ResultsError(Exception):
    pass


def load_results(path, cfg: Config) -> pd.DataFrame:
    """Read and check the results CSV. Raises ResultsError listing every bad row."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=INPUTS + ENDPOINTS + ["round"])

    raw = pd.read_csv(path)
    missing_cols = [c for c in INPUTS if c not in raw.columns]
    if missing_cols:
        raise ResultsError(f"{path.name} is missing columns: {missing_cols}")

    rows, problems = [], []
    for i, row in enumerate(raw.to_dict("records")):
        row = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        try:
            rows.append(Experiment.model_validate(row, context={"config": cfg}).model_dump())
        except ValidationError as e:
            for err in e.errors():
                field = ".".join(str(x) for x in err["loc"])
                msg = err["msg"].removeprefix("Value error, ")
                problems.append(f"  CSV line {i + 2}: {field + ': ' if field else ''}{msg}")
    if problems:
        raise ResultsError(f"{len(problems)} problem(s) in {path.name}:\n" + "\n".join(problems))

    df = pd.DataFrame(rows)
    df["conc_mg_ml"] = [cfg.concentrations[int(np.argmin(np.abs(np.subtract(cfg.concentrations, c))))]
                        for c in df["conc_mg_ml"]]
    return df


# ---- Modelling ------------------------------------------------------------------

def encode(df: pd.DataFrame, cfg: Config) -> torch.Tensor:
    polymer_idx = df["polymer"].map(cfg.polymers.index).to_numpy(dtype=float)
    numeric = df[["conc_mg_ml", "stirrer_rpm", "flow_ml_min"]].to_numpy(dtype=float)
    return torch.tensor(np.column_stack([polymer_idx, numeric]), **tkwargs)


def signs(cfg: Config) -> torch.Tensor:
    """BoTorch maximises, so minimised endpoints are negated."""
    return torch.tensor([-1.0 if cfg.objectives[e].direction == "minimise" else 1.0 for e in ENDPOINTS], **tkwargs)


def fit_model(df: pd.DataFrame, cfg: Config):
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import MixedSingleTaskGP, ModelListGP
    from botorch.models.transforms import Normalize, Standardize
    from gpytorch.mlls import SumMarginalLogLikelihood

    models = []
    for j, ep in enumerate(ENDPOINTS):
        measured = df[df[ep].notna()]
        if len(measured) < 3:
            raise ResultsError(f"need at least 3 measured values of {ep} to fit a model (have {len(measured)})")
        y = torch.tensor(measured[ep].to_numpy(dtype=float), **tkwargs).unsqueeze(-1) * signs(cfg)[j]
        models.append(MixedSingleTaskGP(
            encode(measured, cfg), y, cat_dims=[0],
            input_transform=Normalize(d=4, indices=[1, 2, 3]),
            outcome_transform=Standardize(m=1),
        ))
    model = ModelListGP(*models)
    fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
    return model


def _to_frame(X: torch.Tensor, cfg: Config) -> pd.DataFrame:
    X = X.detach().numpy()
    return pd.DataFrame({
        "polymer": [cfg.polymers[int(round(p))] for p in X[:, 0]],
        "conc_mg_ml": X[:, 1],
        "stirrer_rpm": np.round(X[:, 2]).astype(int),
        "flow_ml_min": np.round(X[:, 3], 2),
    })


N_PER_LEVEL = 200   # random stirrer speed / flow rate settings tried for each polymer + concentration
N_SHORTLIST = 300   # best candidates kept before choosing the batch


def candidate_pool(cfg: Config) -> pd.DataFrame:
    """Every polymer x concentration level, each with N_PER_LEVEL quasi-random stirrer speeds and flow rates,
    rounded to the precision the lab will use."""
    from scipy.stats import qmc
    levels = [(p, c) for p in cfg.polymers for c in cfg.concentrations]
    u = qmc.Sobol(d=2, seed=cfg.seed).random(N_PER_LEVEL * len(levels))   # different settings for each level
    pool = pd.DataFrame({
        "polymer": [p for p, _ in levels for _ in range(N_PER_LEVEL)],
        "conc_mg_ml": [c for _, c in levels for _ in range(N_PER_LEVEL)],
        "stirrer_rpm": np.round(cfg.stirrer_rpm.min + u[:, 0] * (cfg.stirrer_rpm.max - cfg.stirrer_rpm.min)),
        "flow_ml_min": np.round(cfg.flow_ml_min.min + u[:, 1] * (cfg.flow_ml_min.max - cfg.flow_ml_min.min), 2),
    })
    return pool


def initial_design(cfg: Config, n: int) -> pd.DataFrame:
    """First batch when there are no results: k-means over a large random sample of the allowed space."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import pairwise_distances_argmin
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(cfg.seed)
    m = 5000
    pool = pd.DataFrame({
        "polymer": rng.choice(cfg.polymers, m),
        "conc_mg_ml": rng.choice(cfg.concentrations, m),
        "stirrer_rpm": rng.uniform(cfg.stirrer_rpm.min, cfg.stirrer_rpm.max, m),
        "flow_ml_min": rng.uniform(cfg.flow_ml_min.min, cfg.flow_ml_min.max, m),
    })
    features = StandardScaler().fit_transform(pd.get_dummies(pool, columns=["polymer"]))
    kmeans = KMeans(n_clusters=n, n_init=10, random_state=cfg.seed).fit(features)
    picks = pool.iloc[pairwise_distances_argmin(kmeans.cluster_centers_, features)].reset_index(drop=True)
    picks["stirrer_rpm"] = picks["stirrer_rpm"].round().astype(int)
    picks["flow_ml_min"] = picks["flow_ml_min"].round(2)
    return picks


def suggest(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Return the next batch of experiments, with predicted endpoints when a model can be fitted."""
    next_round = int(df["round"].max()) + 1 if df["round"].notna().any() else (1 if len(df) else 0)
    measured = df[df[ENDPOINTS].notna().any(axis=1)]

    if measured.empty:
        out = initial_design(cfg, cfg.batch_size)
    else:
        from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
        from botorch.optim import optimize_acqf_discrete
        from botorch.sampling import SobolQMCNormalSampler

        torch.manual_seed(cfg.seed + next_round)
        model = fit_model(df, cfg)
        pending = df[df[ENDPOINTS].isna().all(axis=1)]
        ref = [cfg.objectives[e].ref * s for e, s in zip(ENDPOINTS, signs(cfg).tolist())]
        acqf = qLogNoisyExpectedHypervolumeImprovement(
            model=model, ref_point=ref, X_baseline=encode(measured, cfg), prune_baseline=True,
            X_pending=encode(pending, cfg) if len(pending) else None,
            sampler=SobolQMCNormalSampler(sample_shape=torch.Size([64])),
        )
        # Score a dense sample of allowed formulations once, then choose the batch from the best ones
        pool = encode(candidate_pool(cfg), cfg)
        with torch.no_grad():
            scores = torch.cat([acqf(pool[i:i + 500].unsqueeze(1)) for i in range(0, len(pool), 500)])
        shortlist = pool[scores.topk(min(N_SHORTLIST, len(pool))).indices]
        X_new, _ = optimize_acqf_discrete(acqf, q=cfg.batch_size, choices=shortlist, max_batch_size=100)
        out = _to_frame(X_new, cfg)

        with torch.no_grad():
            post = model.posterior(encode(out, cfg))   # predict at the rounded values the lab will use
        mean = (post.mean * signs(cfg)).numpy()
        sd = post.variance.sqrt().numpy()
        for j, ep in enumerate(ENDPOINTS):
            out[f"pred_{ep}"] = mean[:, j].round(1)
            out[f"{ep}_sd"] = sd[:, j].round(1)

    out["round"] = next_round
    for ep in ENDPOINTS:
        out[ep] = np.nan   # blank columns for the lab to fill in
    return out


# ---- Progress -------------------------------------------------------------------

def pareto_mask(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """True for rows with both endpoints measured that are on the current Pareto front."""
    from botorch.utils.multi_objective.pareto import is_non_dominated
    mask = pd.Series(False, index=df.index)
    complete = df[df[ENDPOINTS].notna().all(axis=1)]
    if len(complete):
        Y = torch.tensor(complete[ENDPOINTS].to_numpy(dtype=float), **tkwargs) * signs(cfg)
        mask[complete.index] = is_non_dominated(Y).numpy()
    return mask


def progress(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Best value of each endpoint and hypervolume after each round (rows with both endpoints only)."""
    from botorch.utils.multi_objective.box_decompositions.dominated import DominatedPartitioning
    s = signs(cfg)
    ref = torch.tensor([cfg.objectives[e].ref for e in ENDPOINTS], **tkwargs) * s
    complete = df[df[ENDPOINTS].notna().all(axis=1) & df["round"].notna()]
    rows = []
    for r in sorted(complete["round"].unique()):
        so_far = complete[complete["round"] <= r]
        Y = torch.tensor(so_far[ENDPOINTS].to_numpy(dtype=float), **tkwargs) * s
        row = {"round": int(r), "n_complete": len(so_far)}
        for e in ENDPOINTS:
            best = so_far[e].min() if cfg.objectives[e].direction == "minimise" else so_far[e].max()
            row[f"best_{e}"] = best
        row["hypervolume"] = DominatedPartitioning(ref_point=ref, Y=Y).compute_hypervolume().item()
        rows.append(row)
    return pd.DataFrame(rows)


# ---- Command line ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Suggest the next round of formulation experiments.")
    parser.add_argument("--config", default="mobo_config.json")
    parser.add_argument("--results", default="results.csv")
    parser.add_argument("--out", default="suggestions.csv")
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
    except ValidationError as e:
        sys.exit(f"Problem in {args.config}:\n{e}")
    try:
        df = load_results(args.results, cfg)
        out = suggest(df, cfg)
    except ResultsError as e:
        sys.exit(str(e))

    out.to_csv(args.out, index=False)
    print(f"{len(df)} results loaded. Suggestions for round {out['round'].iloc[0]} written to {args.out}:\n")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
