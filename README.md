# MFQ-X streamflow hindcasts

MFQ-X predicts hourly streamflow quantiles up to ten days ahead in gauged and ungauged basins. The experiments use observed future NLDAS-2 weather. Their scores measure streamflow prediction conditional on that weather.

## Quick start

Run from this folder with Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.example_run
```

The example uses the archived gauged weights on two basin excerpts, USGS 01022500 and 01031500. It writes observations and nine raw predictive quantiles in mm/h to `Results/example_predictions.csv`. The basin excerpts cover January 2014 through July 2015 so that each May–July 2015 issue has a full year of antecedent forcing. Both basins were part of the gauged fit. The example shows inference and data formats. Run `notebook/00_two_basin_example.ipynb` for the same example with a plot.

| Folder | Contents |
| --- | --- |
| `src/` | Data loading, model architecture, training, calibration, evaluation, ablations and analysis |
| `notebook/` | Basin selection, training, controlled experiments and analysis notebooks |
| `figure/` | Final Figures 1–15 and S1–S4 as PDF and PNG |
| `example/` | Two basin excerpts, attributes, scaling coefficients and inference weights |

## Model architecture

- Three Transformer encoders read the previous 7 days at hourly resolution, 30 days at six-hourly resolution and 365 days at daily resolution. Each history ends at the issue time. Coarse blocks sum rainfall and potential evaporation and average the other forcing channels.
- An MLP encodes 33 static basin attributes. The gauged model also encodes 168 hours of discharge and its availability mask in six-hour patches. The separately fitted ungauged model uses a learned state and no target-basin discharge.
- A causal GRU encodes hourly future weather. Each lead query attends to the history and future weather through that lead. This keeps later weather out of earlier predictions.
- The head predicts the median and positive offsets that keep the quantiles ordered. It predicts probabilities 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95 and 0.99, at 39 leads from +1 to +240 h.

The continental configuration uses latent width 96, four attention heads and two layers per history encoder. Start with [the model definition](src/step2_model.py), [batch construction](src/step2_mfgap_batches.py) and [Figure 1](figure/Figure_01_MFQX_framework.pdf).

## Experiments

| Experiment | Design |
| --- | --- |
| Continental | Train on 1980–2005, select and calibrate on 2006–2014, and test on daily issues from 2015–2025. The shared reporting cohort has 503 basins. Models are fitted separately for the gauged case and ten held-out spatial folds. |
| Continental MF-LSTM | The gauged model predicts all leads from one issue. The original ungauged model is a one-step observed-forcing simulation and is used as a comparison only at +1 h. |
| Controlled ungauged comparison | Fit nine model configurations with seeds 110, 211 and 312 on 45 basins. Evaluate the same weekly issues and all 39 leads in 16 held-out basins across nine ecoregions. The configurations include compact MFQ-X, a Transformer fed hourly patches, quantile MF-LSTM and six architecture variants. |
| Probabilistic reference | Fit lead- and flow-bin-specific empirical residual quantiles around gauged MF-LSTM using pretest data. Verify those distributions on shared weekly test rows. The controlled study also trains a direct quantile MF-LSTM with the same objective as MFQ-X. |

The point comparison uses MFQ-X medians and reports NSE, KGE, RMSE and MAE. Distributional verification reports approximate CRPS, coverage, interval width and Q95 exceedance scores. Peak magnitude, timing and event detection are scored on complete 39-lead trajectories. All fitted scalers, early stopping data and calibration data precede the temporal test window. Ungauged split basins do not contribute to those fitted quantities.

## Reproduce the analyses

1. Set `CAMELSH_ROOT` to the complete aligned archive. The package expects `timeseries/<gage>.nc` with an hourly `DateTime` coordinate, `Hourly/<gage>_hourly.nc` with `time` and `streamflow`, and `attributes/camels_attributes_v2.0/` with the five CAMELS attribute tables. The basin-selection notebook also uses the two named GAGES-II attribute tables listed in its setup cell.
2. Run `python -m src.setup_study` to unpack the fixed splits and published aggregates into `Results/`. The command fills missing files. Run notebook 01 only to audit or reconstruct the original basin screening.
3. Use notebooks 02 and 03 for the continental fits and evaluation, and notebook 04 for the controlled benchmark and residual reference. Their training flags are off by default. Enable one stage at a time. The precomputed residual plot uses the shipped aggregates. A fresh residual fit needs the continental MF-LSTM checkpoint and both models' row-level prediction exports.
4. Use notebook 05 for the revised paper plots supported by the bundled aggregates. The separate `figure_workflows/` notebooks preserve the additional stage-by-stage analyses, including flood-frequency fitting, attribute perturbation and Shapley attribution. Those workflows may need the full data, checkpoints or intermediate caches, and their development figure numbers may differ from the paper.

To regenerate the revised plots from the frozen aggregates without the full archive, start Jupyter from this folder and run notebook 05. The notebook writes to `Results/figures/paper/`. The 19 figures in `figure/` are the final submission images. The archive contains study manifests and plotting statistics, while the large hourly archive, continental checkpoints and row-level caches stay external.

## Data provenance

The project used aligned NLDAS-2 and USGS files through 31 December 2025. The CAMELSH v6 public release provides hourly discharge through 31 December 2024. A full 2015–2025 rerun needs the aligned 2025 extension used in the study. The two excerpts and packaged aggregate tables support the quick start and selected figure replays. [CAMELSH paper](https://doi.org/10.1038/s41597-025-05612-6) · [CAMELSH v6](https://doi.org/10.5281/zenodo.16729675) · [CAMELS v2.0 attributes](https://doi.org/10.5065/D6G73C3Q)
