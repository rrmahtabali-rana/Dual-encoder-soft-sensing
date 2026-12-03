"""Train or replay the fixed Fortuna C4 model on the original benchmark workbook."""

import argparse
import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference"
WORKBOOK_SHA256 = "d1f12848f6bef1b94c513ce7370c998b2e31e617a3e23de1c5a99d4779e6e4aa"
GENERATOR_JOBS = (
    ("prefix_480", 480, 800, 101),
    ("prefix_800", 800, 1120, 102),
    ("prefix_1120", 1120, 1436, 103),
    ("final_generator", 1436, 2394, 104),
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["replay", "train"])
    p.add_argument("--data", type=Path, default=ROOT / "data" / "TDWT.xlsx")
    p.add_argument("--output", type=Path, help="New run directory (default: runs/MODE)")
    args = p.parse_args()
    data = args.data.resolve()
    out = (args.output or ROOT / "runs" / args.mode).resolve()
    if not data.is_file() or digest(data) != WORKBOOK_SHA256:
        p.error("Supply the original TDWT.xlsx specified in README.md via --data.")
    import numpy as np
    import pandas as pd

    import point
    import uncertainty

    point.configure()
    point.SOURCE = data
    point.OUT = out / "point"
    uncertainty.OUT = out / "uncertainty"
    if out.exists():
        p.error(f"Output directory already exists: {out}. Choose a new --output path.")
    if args.mode == "replay":
        manifest = json.loads((REFERENCE / "sha256.json").read_text())
        for name, expected in manifest.items():
            if digest(REFERENCE / name) != expected:
                raise ValueError(f"Checkpoint checksum mismatch: {name}")
    out.mkdir(parents=True, exist_ok=False)
    if args.mode == "replay":
        for name in manifest:
            destination = out / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REFERENCE / name, destination)
    else:
        for job in GENERATOR_JOBS:
            point.generator_job(job)
    point.generated_dataset(GENERATOR_JOBS)
    if args.mode == "train":
        for seed in uncertainty.SEEDS:
            point.downstream_job(
                ("AR_dual_encoder", asdict(point.base_config()), True, seed)
            )
            uncertainty.train_variance(seed, 60)
    metrics = uncertainty.evaluate_fixed()
    metrics.to_csv(out / "test_metrics.csv", index=False)
    if args.mode == "replay":
        expected = pd.read_csv(REFERENCE / "expected.csv").set_index("seed")
        actual = metrics.set_index("seed")
        pd.testing.assert_index_equal(actual.index, expected.index)
        for col in expected.columns:
            tolerance = 2e-5 if col == "MPIW" else 2e-6
            np.testing.assert_allclose(
                actual[col],
                expected[col],
                atol=tolerance,
                rtol=0,
                err_msg=f"Replay differs from archive for {col}",
            )
    print(
        metrics[["seed", "n", "RMSE", "MAE", "R2", "PICP", "MPIW"]].to_string(
            index=False
        )
    )
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
