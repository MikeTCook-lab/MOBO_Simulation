# MOBO for nanoprecipitation formulations

Multi-objective Bayesian optimisation (MOBO) with [BoTorch](https://botorch.org) to find polymer nanoparticle formulations that balance small particle size against high encapsulation efficiency (EE). This is a common task in nanoscience research, as both endpoints are critical to the quality of a medicinal product. Design-of-Experiments approaches have been used, including by my group ([here](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0222858) and [here](https://onlinelibrary.wiley.com/doi/full/10.1002/mame.202500274)), but Bayesian optimisation is a preferred approach for large experimental spaces and autonomous discovery.

The design space in this problem is:

| Input | Values |
|---|---|
| Polymer | PLGA, PCL, PEG-PCL |
| Polymer concentration | 1, 2.5, 5, 7.5, 10, 15, 20, 25 mg/mL |
| Stirrer speed | 200–1500 rpm |
| Organic-phase flow rate | 0.1–5 mL/min |

The optimiser fits one Gaussian process per endpoint (`MixedSingleTaskGP`, treating polymer as categorical) and picks each batch with qLogNEHVI (noisy expected hypervolume improvement). The first batch is chosen by k-means clustering so it spreads across the design space.

## Files

| File | What it is |
|---|---|
| `Simulated_MOBO_Nanoprecipitation.ipynb` | Practice notebook: runs a 10-round simulated campaign on the simulated dataset and plots progress, the Pareto front and a UMAP of where each round explored. |
| `make_formulation_dataset.py` | Generates the simulated dataset. |
| `formulation_dataset.csv` | The simulated dataset (8000 formulations). |
| `mobo_pipeline.py` | Pipeline for real experiments: validates data with pydantic, fits the model, suggests the next batch. |
| `mobo_config.json` | Settings for the pipeline: polymers, concentration levels, ranges, reference point, batch size. |
| `MOBO_Lab_Pipeline.ipynb` | Notebook front end for the pipeline: checks the data, makes suggestions, plots progress. |

## About the simulated data

`formulation_dataset.csv` is **not real data**. It follows qualitative trends reported for nanoprecipitation (size grows with polymer concentration and flow rate and falls with stirring speed; EE rises with concentration and saturates; PEG-PCL gives the smallest particles, PCL the highest EE), but the magnitudes are invented. It is for testing the optimiser only.

## Installation

```
pip install -r requirements.txt
```

## Using the pipeline on real experiments

1. Edit `mobo_config.json` to match your process (polymers, concentration levels, stirrer speed and flow rate ranges, reference point, batch size).
2. Record results in `results.csv` with the columns

   `polymer, conc_mg_ml, stirrer_rpm, flow_ml_min, size_nm, ee_pct, round`

   Extra columns (notes, batch IDs) are ignored.
   - Leave an endpoint blank if it hasn't been measured: that row is skipped for that endpoint only.
   - A row with both endpoints blank counts as an experiment in progress, so similar formulations aren't suggested again.
3. Suggest the next batch, either by running `MOBO_Lab_Pipeline.ipynb` or with

   ```
   python mobo_pipeline.py --config mobo_config.json --results results.csv --out suggestions.csv
   ```

   With no results yet, the first batch is chosen by k-means across the allowed formulations.
4. Run the suggested experiments, copy the rows into `results.csv` with the measured values filled in, and repeat.

Every row is checked before modelling (polymer and concentration must be allowed values, speeds and flow rates within range, size above zero, EE between 0 and 100), and all problems are reported together with their CSV line numbers.

`results.csv` and `suggestions.csv` are listed in `.gitignore`, so real lab data is not uploaded.
