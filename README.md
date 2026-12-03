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


The script saves trial-level and chart-level CSVs, checks the warning counts and prediction-error summaries against the archived experiment, and writes the fixed limits to `limits.csv`.

Ready-to-view copies of the three tables and two figures are included under `paper/monitoring/`.
