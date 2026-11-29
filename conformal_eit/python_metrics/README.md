# Python: segmentation metrics and figures

Uses the data already cached by `main_conformal.m` (and `run_exp3.m` for the real
phantoms); nothing is re-simulated. Run the MATLAB code first.

## Setup
```
cd conformal_eit/python_metrics
pip install -r requirements.txt
```

## Scripts
| Script | What it does | Output (in `conformal_eit/results/`) |
|---|---|---|
| `run_seg_metrics.py` | Scores the GREIT 25% rule and the conformal inner / outer sets with Dice, IoU, sensitivity, specificity, precision, accuracy, balanced accuracy, MCC, SSIM, boundary F1, HD95, ASSD and area ratio (about 2 min) | `exp5_seg_metrics.csv`, `exp5_seg_metrics_table.tex` |
| `make_fig_model_error.py` | Pixel error bars versus model-error level, from `exp2_intervals.csv` | `exp2_model_error.png` |
| `make_fig_ktc.py` | Real KTC2023 phantoms: truth, GREIT image, conformal sets (leave-one-out) | `fig_ktc_examples.png` |
| `run_comparison.py` | Compares the conformal sets with three established reconstructions read with the 25% rule: one-step Gauss–Newton (NOSER prior), Tikhonov regularisation and total variation. Weights are tuned on the tuning sets; simulated TV images come from the MATLAB cache (about 6 min, mostly TV on the real data) | `exp6_comparison_regions.csv`, `exp6_comparison_metrics.csv`, `exp6_comparison_tables.tex` |
| `run_topology.py` | Topology-aware conformal segmentation: object-level guarantees (anomalies missed entirely, spurious components), Betti numbers, object-level errors and persistence-based counting for all sets; needs `data/exp6_recon_cache.npz` from `run_comparison.py` for the Gauss–Newton, Tikhonov and TV rows (about 3 min) | `exp7_topology_sets.csv`, `exp7_topology_counting.csv`, `fig_topology.png` |
| `seg_metrics.py` | Metric definitions used by `run_seg_metrics.py` | |
| `topology.py` | Connected components (8-connectivity), Betti numbers, object matching, 0-dimensional persistent homology by union–find | |
| `make_kit_phantoms.py` | Draws the random simulated phantoms for the three KIT tanks (agar cylinder, agar chest, head) and writes their parameters, so MATLAB only has to simulate them | `data/kit_phantoms_{cyl,chest,head}.csv` |
| `kit_photo_gt.py` | Traces the true inclusion outlines from the KIT photographs (agar pieces by colour, head target from the screw marker) and saves check images | `data/kit_gt/*.npz`, `data/kit_gt/check_*.png` |
| `run_kit.py` | Experiment 8: calibrates on each tank's simulated phantoms, then tests on the real KIT measurements. Repeats every analysis of Experiments 1–7 per tank: anomaly sets and their validity versus alpha, leave-one-setup-out calibration on the real data, the noise-normalised score, sets from Bayes/BAE/TV images, error bars with GREIT, Bayes, BAE and TV (and Bayes/BAE credible intervals), intervals for the total change and the area, Gauss–Newton/Tikhonov/TV comparison, segmentation metrics, topology and counting; needs `data/kit_<tank>.mat` from `run_exp8.m` (about 35 min) | `exp8_kit_sets.csv`, `exp8_kit_metrics.csv`, `exp8_kit_realcal.csv`, `exp8_kit_othersets.csv`, `exp8_kit_errbars.csv`, `exp8_kit_region.csv`, `exp8_kit_info.json`, `exp8_kit_figdata.npy` |
| `make_fig_kit.py` | KIT figures: examples (photo, true outline, GREIT image, conformal sets), topology (persistence diagrams, outer-set components) and realised risk versus alpha | `fig_kit_examples.png`, `fig_kit_topology.png`, `fig_kit_validity.png` |
| `run_stats.py` | Experiment 9: ablation study (set components, reconstruction dependency, error-bar components) and statistical tests (Friedman + post-hoc Wilcoxon with Holm correction, paired permutation tests, bootstrap 95% CIs, effect sizes, one-sided test of the realised calibration risk); needs the outputs of Experiments 1–8 (about 3 min) | `exp9_*.csv`, `fig_stats_risk.png` |

All scripts accept `--root C:/path/to/EIT_Hybrid_Project` if the folder is moved, and `--alpha`.

## Photograph row in the real-phantom figure
`make_fig_ktc.py` adds a top row of photographs if it finds
`ktc_photo_data1.jpg`, `ktc_photo_data17.jpg`, `ktc_photo_data24.jpg` and `ktc_photo_data9.jpg`
in `paper/figures/ktc_photos/` (or the folder given with `--photos`). It then writes the
figure to `paper/figures/fig_ktc_examples.png` instead. The photographs come from the
KTC2023 paper (Räsänen et al., Applied Mathematics for Modern Challenges 2(2), 2024), are
not part of the open dataset and are not distributed with this code.

## Protocol
- Simulated levels 0-3: 200 random 50/50 calibration/test splits, metrics averaged over the
  test phantoms and then over splits (same design as Experiment 1; the splits are drawn in
  Python, so they are not the identical splits MATLAB drew).
- Real KTC2023: leave-one-out over the 25 phantoms, same registration as Experiment 3.
- Distances (HD95, ASSD) are in units of the tank radius; one pixel is 1/16 of the radius.

## Experiment 8: the KIT4/KIT5 dataset (second real dataset)
Data: Hamilton et al., Zenodo, doi:10.5281/zenodo.24120439 (CC BY 4.0). Download
`AgarCylinderPhantom.zip`, `AgarChestPhantom.zip` and `HeadPhantom.zip` and unzip all three into
`conformal_eit/data/kit_download/`, so that it contains the folders `AgarCylinderPhantom/`,
`AgarChestPhantom/` and `HeadPhantom/`. The raw data are not committed to GitHub.

Run order (from `conformal_eit/`):
1. `python python_metrics/make_kit_phantoms.py`  (seconds)
2. `python python_metrics/kit_photo_gt.py`  (about 1 min; look at `data/kit_gt/check_*.png`)
3. In MATLAB: `run('conformal_eit/run_exp8.m')`  (about 30–40 min; set `QUICK = true` for a short test)
4. `python python_metrics/run_kit.py`  (about 35 min)
5. `python python_metrics/make_fig_kit.py`

Notes:
- The simulated phantoms use the tank meshes shipped with the data; the measurement noise level is
  taken from the part of the real data that no conductivity change can explain.
- The head-tank target radii are 1.5 cm and 2.0 cm (the 3.0 / 4.0 cm in the data sheet are diameters).
- Ground truth comes from the photographs, so it is accurate to a few millimetres only; the head
  target depth is not known from the photos.

## Experiment 9: ablation study and statistical tests
Run after everything else (it reads the cached data of Experiments 1–8, including
`data/exp6_recon_cache.npz` from `run_comparison.py` and `results/exp8_kit_figdata.npy` from `run_kit.py`):

    python python_metrics/run_stats.py

Outputs in `results/`: `exp9_ablation_sets.csv` and `exp9_ablation_tests.csv` (Table 7),
`exp9_recon_dependency.csv`, `exp9_recon_friedman.csv`, `exp9_recon_tests.csv` (Table 8),
`exp9_errorbars.csv` (Table 9), `exp9_friedman.csv` and `exp9_tests.csv` (Table 10),
`exp9_calibration_risk.csv` and `fig_stats_risk.png` (Figure 9), `exp9_kit_per_setup.csv`.
Units of analysis: phantom (simulations: averaged over the splits where it is a test phantom;
KTC2023: leave one out) or setup (KIT4/KIT5, repeats averaged).
