# Fortuna C4 dual-encoder Mamba–TCN

Recreate the fixed soft sensor for bottom-product C4 composition on the Fortuna debutanizer benchmark. This repository contains the original model layers, causal feature construction, training routines and reference checkpoints for downstream seeds **42, 43 and 44**. Every seed uses the same configuration.

## Run

Use Python 3.12 in a virtual environment. The reference run used Linux, Python 3.12.14, and PyTorch 2.15.0+cpu with two CPU threads. Install the pinned packages:

```sh
python -m pip install -r requirements.txt
```

Place the original headerless **TDWT.xlsx** workbook in the repository root. It contains 2,394 chronological records, seven sensor columns, and the C4 target, with an optional leading sample identifier. The archival workbook is supplied separately. Its SHA-256 is `d1f12848f6bef1b94c513ce7370c998b2e31e617a3e23de1c5a99d4779e6e4aa`.

**Train from scratch** (recreate the generators, point predictors, variance heads and calibration):

```sh
python reproduce.py train --data TDWT.xlsx
```

**Replay the reference checkpoints** (regenerate the windows, forecasts and calibrated intervals, then compare the metrics with the archive):

```sh
python reproduce.py replay --data TDWT.xlsx
```

Each command writes to its own directory under `runs/`. Use `--output PATH` for a new run elsewhere. In either mode, `test_metrics.csv` contains results by seed, and `uncertainty/seed42/predictions.csv` contains the forecast, observed C4, interval bounds, split and original row index. Use the 360 rows labeled `test` when scoring test predictions.

## Fixed model and training procedure

1. At origin *t*, C4 is available through *t−3*. A generator reconstructs *t−2* and then *t−1*, rebuilding C4-history features after each step. Three generators fitted on progressively longer historical prefixes supply downstream training windows. A fourth generator supplies validation, calibration and test windows.
2. The downstream model uses windows of 24 steps × 118 features (98 sensor features and 20 C4-history features). The fused branch processes all features, and the sensor-level branch separately encodes each of the seven sensor histories with shared weights. Both use the archived custom selective state-space block and causal TCN. The gated residual fusion coefficient is 0.6.
3. A ridge fit on seven C4 lags (1, 2, 3, 5, 8, 13, 21) provides the fixed autoregressive forecast. The neural mean head supplies an additive correction. The generator and downstream predictor are fitted separately with Huber loss for 60 epochs per fit. Checkpoints are selected by validation RMSE. Generator training uses every second eligible origin. Downstream training uses every eligible training origin.
4. After point training, only the log-variance head is fitted for 60 epochs and selected by validation Gaussian NLL. Each of 64 dropout passes repeats both reconstruction calls and downstream prediction. For the 95% interval, the multiplier is the 225th smallest normalized error among 235 eligible calibration observations. Intervals are centered on deterministic forecasts.
5. Zero-based nominal split boundaries are 1436, 1795 and 2034. Warm-up, label-availability embargoes and the calibration timing rule leave 954 downstream training origins, 359 validation origins, 235 eligible interval-calibration origins and 360 test origins. The test segment is the historical benchmark used in the study.

## Reference checkpoint results

| Downstream seed | RMSE | MAE | R² | 95% interval coverage | Mean interval width |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.012395 | 0.009305 | 0.995673 | 94.44% | 0.04593 |
| 43 | 0.014131 | 0.010594 | 0.994376 | 90.83% | 0.04642 |
| 44 | 0.012174 | 0.009108 | 0.995826 | 92.50% | 0.04831 |

Across these three downstream seeds, mean ± sample SD is 0.01290 ± 0.00107 for RMSE, 0.00967 ± 0.00081 for MAE, and 0.99529 ± 0.00080 for R². The replay command checks individual seed results against `reference/expected.csv`. Fresh fits can vary with the numerical environment. The fitting command saves freshly trained weights in its own output directory.

## Input perturbations and statistical process monitoring (Tables V–VII, Figs. 13–14)

Run the monitoring replay directly from the included seed-42 checkpoints:

```sh
python monitoring.py --data TDWT.xlsx
```

The default output folder is `runs/monitoring/`. Use `--output PATH` to write another run to a new folder, and `--workers 4` if four CPU workers are available. The workbook and the saved seed-42 generator and predictor are sufficient; this command runs independently of point-model training and interval calibration.

The script adds Gaussian noise to 20 historical C4 readings at nine standard deviations, with 30 paired draws at three calibration and six test locations (2,430 disturbed replays). It rebuilds C4 history under the original three-sample delay. Each chart receives an absolute prediction error when the reference becomes available. Fixed limits are estimated from all 235 eligible calibration residuals by a stationary block bootstrap. The deterministic clean sequences have 232 and 357 reviewable residual updates, respectively.

| Manuscript item | File in the output folder | Contents |
| --- | --- | --- |
| Table V | `Table_V_prediction_errors.csv` | Clean and disturbed episode MAE and RMSE; RMSE is the square root of mean episode MSE over the 20 affected forecasts. |
| Table VI | `Table_VI_Shewhart.csv` | Timely Shewhart warnings within ten affected residual updates and detections with a quiet paired clean window. |
| Table VII | `Table_VII_clean_warnings.csv` | New warning episodes and updates spent in warning on the two clean sequences. |
| Fig. 13 | `Fig_13_timely_detection.pdf` and `.png` | Mean timely detection by chart, with minimum–maximum bands across locations. |
| Fig. 14 | `Fig_14_monitoring_replay.pdf` and `.png` | First saved draw at test input indices 300–319 for σ = 0.010, 0.020, 0.025 and 0.050. The first two rows use forecast index and the chart rows use reference review index. |

The script saves trial-level and chart-level CSVs, checks the warning counts and prediction-error summaries against the archived experiment, and writes the fixed limits to `limits.csv`.

Ready-to-view copies of the three tables and two figures are included under `paper/monitoring/`.
