"""Simulated nanoparticle formulation dataset (nanoprecipitation-style) for MOBO practice.

Inputs:
    polymer          : PLGA | PCL | PEG-PCL
    conc_mg_ml       : polymer concentration in the organic phase (discrete levels)
    stirrer_rpm      : aqueous-phase stirring speed (200-1500 rpm)
    flow_ml_min      : organic-phase addition rate (0.1-5 mL/min)
Endpoints:
    size_nm          : Z-average particle size (lower is better)
    ee_pct           : encapsulation efficiency of a hydrophobic drug (higher is better)

The trends are qualitative ones reported in the nanoprecipitation literature, with made-up magnitudes:
  - size grows with polymer concentration (more viscous organic phase, slower solvent diffusion)
  - size shrinks with stirring speed (faster mixing / supersaturation) and grows with addition rate
  - PEG-PCL self-assembles into the smallest particles, PCL gives the largest (slow-crystallising, hydrophobic)
  - EE rises with polymer concentration and saturates (more matrix to trap the drug)
  - EE falls at high addition rate and very high shear (drug partitions to the aqueous phase)
  - PCL has the highest EE for a lipophilic drug; PEG-PCL the lowest (hydrophilic corona, small core)
  - high concentration + slow stirring causes aggregation (large, polydisperse particles)
This sets up a real trade-off: concentration helps EE but hurts size.
"""
import numpy as np
import pandas as pd

POLYMERS = {
    #           base size (nm), size conc exponent, max EE (%), EE half-saturation conc (mg/mL)
    "PLGA":    dict(d0=170.0, a=0.35, ee_max=82.0, c_half=4.0),
    "PCL":     dict(d0=210.0, a=0.40, ee_max=90.0, c_half=5.0),
    "PEG-PCL": dict(d0=85.0,  a=0.25, ee_max=68.0, c_half=3.0),
}
CONCENTRATIONS = [1.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0]
RPM_RANGE = (200.0, 1500.0)
FLOW_RANGE = (0.1, 5.0)


def true_size(polymer, c, rpm, flow):
    p = POLYMERS[polymer]
    size = p["d0"] * (c / 5.0) ** p["a"] * (rpm / 800.0) ** -0.30 * (flow / 1.0) ** 0.12
    # aggregation when the polymer is concentrated and mixing is poor
    agg = 1.0 + 1.5 / (1.0 + np.exp(-(c / 10.0 - rpm / 500.0) * 3.0))
    return size * agg


def true_ee(polymer, c, rpm, flow):
    p = POLYMERS[polymer]
    ee = p["ee_max"] * c / (c + p["c_half"])
    ee *= 1.0 - 0.06 * np.log1p(flow)                   # fast addition -> drug loss
    ee *= 1.0 - 0.10 * ((rpm - 700.0) / 800.0) ** 2     # mild optimum around 700 rpm
    return np.clip(ee, 0.0, 100.0)


def simulate(n=8000, seed=0, size_cv=0.08, ee_sd=3.0):
    rng = np.random.default_rng(seed)
    polymer = rng.choice(list(POLYMERS), size=n)
    c = rng.choice(CONCENTRATIONS, size=n)
    rpm = np.round(rng.uniform(*RPM_RANGE, size=n), -1)
    flow = np.round(rng.uniform(*FLOW_RANGE, size=n), 2)

    size = np.array([true_size(*row) for row in zip(polymer, c, rpm, flow)])
    ee = np.array([true_ee(*row) for row in zip(polymer, c, rpm, flow)])
    size *= rng.lognormal(0.0, size_cv, size=n)
    ee = np.clip(ee + rng.normal(0.0, ee_sd, size=n), 0.0, 100.0)

    return pd.DataFrame({
        "polymer": polymer, "conc_mg_ml": c, "stirrer_rpm": rpm, "flow_ml_min": flow,
        "size_nm": size.round(1), "ee_pct": ee.round(1),
    })


if __name__ == "__main__":
    df = simulate()
    df.to_csv("formulation_dataset.csv", index=False)
    print(df.head())
    print(df.groupby("polymer")[["size_nm", "ee_pct"]].describe().round(1).T)
