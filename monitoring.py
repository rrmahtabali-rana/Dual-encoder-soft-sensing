"""Replay historical-input disturbances using the frozen Fortuna seed-42 model."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
import uncertainty as model
from reproduce import WORKBOOK_SHA256, digest

CAL_START, CAL_N, TEST_START, TEST_N = 1797, 235, 2034, 360
DELAY, BURST, TIMELY, CLEAR = 3, 20, 10, 5
LEVELS = (0.0025, 0.005, 0.01, 0.02, 0.025, 0.05, 0.10, 0.15, 0.20)
TAIL = 40
LOCATIONS = {"calibration": (40, 100, 180), "test": (20, 60, 136, 160, 260, 300)}
BOUNDS = {"calibration": (CAL_START, CAL_N), "test": (TEST_START, TEST_N)}
CHARTS = ("Shewhart", "EWMA", "CUSUM")
STATE = None


def statistics(z):
    """One-sided charts, vectorized across independent bootstrap streams."""
    ewma, cusum = np.zeros_like(z), np.zeros_like(z)
    e, c = np.zeros(z.shape[:-1]), np.zeros(z.shape[:-1])
    for j in range(z.shape[-1]):
        e = 0.1 * z[..., j] + 0.9 * e
        c = np.maximum(0.0, c + z[..., j] - 0.25)
        ewma[..., j], cusum[..., j] = e, c
    return np.stack((z, ewma, cusum), axis=-2)


def bootstrap(z, n, horizon, seed, length=48):
    rng = np.random.default_rng(seed)
    ix = np.empty((n, horizon), dtype=int)
    ix[:, 0] = rng.integers(len(z), size=n)
    for j in range(1, horizon):
        ix[:, j] = np.where(
            rng.random(n) < 1 / length,
            rng.integers(len(z), size=n),
            (ix[:, j - 1] + 1) % len(z),
        )
    return statistics(z[ix]).max(axis=-1)


def warnings(errors, center, scale, limits):
    score = statistics((errors - center) / scale)
    warning = np.zeros(score.shape, dtype=bool)
    for i in range(len(CHARTS)):
        active, quiet = False, 0
        for j, z in enumerate(score[i]):
            if z > limits[i]:
                active, quiet = True, 0
            elif active:
                quiet = quiet + 1 if z < limits[i] else 0
                if quiet >= CLEAR:
                    active, quiet = False, 0
            warning[i, j] = active
    begins = warning & ~np.column_stack((np.zeros(len(CHARTS), bool), warning[:, :-1]))
    return score, warning, begins


def initialize(data_path):
    global STATE
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model.exp.SOURCE = data_path
    model.exp.OUT = ROOT / "reference/point"
    model.OUT = ROOT / "reference/uncertainty"
    gs, data, gm = model.generator_setup()
    st, dm = model.state_model(42)
    STATE = gs, data, gm, st, dm, model.exp.core.Config(**gs["config"])


@torch.inference_mode()
def predict(origins, modified_history=None):
    gs, data, gm, st, dm, cfg = STATE
    if modified_history is not None:
        from copy import copy

        data = copy(data)
        data.y = torch.as_tensor(modified_history, dtype=torch.float32)
        data.ewm = torch.as_tensor(
            model.exp.core.ewma_prefix(modified_history, data.spec.c4_ewma),
            dtype=torch.float32,
        )
    parts = []
    for batch in np.array_split(origins, (len(origins) + 95) // 96):
        w, reconstruction = model.generator_window(data, gm, batch, cfg)
        inputs = model.transform_window(w, data, st["scalers"])
        mu, _ = dm(inputs)
        lag = inputs[:, -1, dm.lag_index] * dm.lag_std + dm.lag_mean
        baseline = dm.coef[0] + lag @ dm.coef[1:]
        point = mu * st["scalers"]["y_std"] + st["scalers"]["y_mean"]
        parts.append(torch.column_stack((point, baseline, reconstruction)).numpy())
    return np.concatenate(parts, axis=0)


def run_burst(job):
    split, offset, rep, sigma, raw_y, clean_mu = job
    start, n = BOUNDS[split]
    inject_at = start + offset
    affected = offset + DELAY
    # Carry chart state through the clean prefix and replay the burst plus its bounded tail.
    stop = min(n - DELAY, affected + BURST + TAIL)
    origins = start + np.arange(affected, stop)
    rng = np.random.default_rng(np.random.SeedSequence([20261119, inject_at, rep]))
    noise = sigma * rng.standard_normal(BURST)
    changed = raw_y.copy()
    changed[inject_at : inject_at + BURST] += noise
    noisy = predict(origins, changed)
    full_point = np.r_[clean_mu[:affected, 0], noisy[:, 0]]
    target = raw_y[start : start + stop]
    err = np.abs(target - full_point)
    clean_err = np.abs(target - clean_mu[:stop, 0])
    return (
        split,
        offset,
        rep,
        sigma,
        float(np.sqrt(np.mean(noise**2))),
        noisy,
        err,
        clean_err,
    )


def main(out, workers, data_path):
    repeats = 30
    start_time = time.monotonic()
    if digest(data_path) != WORKBOOK_SHA256:
        raise ValueError("Supply the original TDWT.xlsx specified in the README.")
    manifest = json.loads((ROOT / "reference/sha256.json").read_text())
    for checkpoint in (
        "point/generators/final_generator/model.pt",
        "uncertainty/seed42/variance_model.pt",
    ):
        if digest(ROOT / "reference" / checkpoint) != manifest[checkpoint]:
            raise ValueError(f"Checkpoint checksum mismatch: {checkpoint}")
    out.mkdir(parents=True, exist_ok=False)
    _, raw_y, _, _ = model.exp.core.read_data(data_path)
    origin = np.r_[CAL_START + np.arange(CAL_N), TEST_START + np.arange(TEST_N)]
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialize,
        initargs=(data_path,),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        outputs = np.concatenate(
            list(pool.map(predict, np.array_split(origin, workers)))
        )
        oracle = outputs[:, 0]
        prediction = dict(zip(BOUNDS, np.split(outputs, [CAL_N])))
        abs_error = np.abs(raw_y[origin] - oracle)
        ref = abs_error[:CAL_N]
        center, scale = ref.mean(), ref.std(ddof=1)
        z = (ref - center) / scale
        horizon = TEST_N - DELAY
        boot = bootstrap(z, 5000, horizon, 20261119)
        limits = np.quantile(boot, 0.95, axis=0, method="higher")
        validate = bootstrap(z, 2000, horizon, 20261120)
        held_rate = (validate > limits).mean(axis=0)
        pd.DataFrame(
            {
                "chart": CHARTS,
                "center": center,
                "scale": scale,
                "ucl": limits,
                "bootstrap_check_crossing_fraction": held_rate,
            }
        ).to_csv(out / "limits.csv", index=False)
        clean = {}
        streams = []
        for key, (lo, n) in BOUNDS.items():
            errors = np.abs(raw_y[lo : lo + n] - prediction[key][:, 0])
            clean[key] = warnings(errors, center, scale, limits)
            for j, name in enumerate(CHARTS):
                score, on, entry = [a[j] for a in clean[key]]
                for idx in range(n):
                    streams.append(
                        (
                            key,
                            name,
                            lo + idx,
                            lo + idx + DELAY,
                            idx + DELAY < n,
                            errors[idx],
                            score[idx],
                            on[idx],
                            entry[idx],
                        )
                    )
        pd.DataFrame(
            streams,
            columns=[
                "split",
                "chart",
                "prediction_origin",
                "review_clock",
                "within_horizon",
                "abs_error",
                "statistic",
                "warning",
                "new_alarm",
            ],
        ).to_csv(out / "clean_stream.csv", index=False)
        jobs = [
            (key, loc, rep, sigma, raw_y, prediction[key])
            for key in BOUNDS
            for loc in LOCATIONS[key]
            for rep in range(repeats)
            for sigma in LEVELS
        ]
        episodes, example, perturb_points = [], [], []
        for k, (split, offset, rep, sigma, rms, noisy, err, clean_err) in enumerate(
            pool.map(run_burst, jobs, chunksize=3), 1
        ):
            lo, n = BOUNDS[split]
            affected = offset + DELAY
            first_clock = lo + affected + DELAY
            stop = affected + BURST
            clean_score, clean_on, clean_new = clean[split]
            score, on, begins = warnings(err, center, scale, limits)
            detect = slice(affected, affected + TIMELY)
            eval_window = slice(affected, stop)
            base = dict(
                split=split,
                offset=offset,
                input_start=lo + offset,
                first_affected_prediction=lo + affected,
                first_review_clock=first_clock,
                sigma=sigma,
                repetition=rep + 1,
                realized_rms=rms,
                clean_mae=clean_err[eval_window].mean(),
                noisy_mae=err[eval_window].mean(),
                clean_mse=np.mean(clean_err[eval_window] ** 2),
                noisy_mse=np.mean(err[eval_window] ** 2),
            )
            for i, name in enumerate(CHARTS):
                preactive = bool(on[i, affected - 1])
                trigger = np.flatnonzero(begins[i, detect])
                new = bool(len(trigger) and not preactive)
                paired_quiet = not bool(
                    clean_on[i, affected - 1 : affected + TIMELY].any()
                )
                episodes.append(
                    dict(
                        **base,
                        chart=name,
                        preactive=preactive,
                        clean_window_quiet=paired_quiet,
                        timely_new=new,
                        paired_clean_quiet_hit=new and paired_quiet,
                        delay_from_input=int(trigger[0]) + 2 * DELAY if new else np.nan,
                        tail_updates=len(err) - stop,
                        post_burst_warning_steps=int(on[i, stop:].sum()),
                    )
                )
                if split == "test" and offset == 136 and sigma == 0.1 and rep == 0:
                    for t in range(len(err)):
                        example.append(
                            (
                                name,
                                lo + t,
                                lo + t + DELAY,
                                score[i, t],
                                clean_score[i, t],
                                limits[i],
                                on[i, t],
                            )
                        )
            for t in range(affected, len(err)):
                perturb_points.append(
                    (
                        split,
                        offset,
                        rep + 1,
                        sigma,
                        lo + t,
                        lo + t + DELAY,
                        t < stop,
                        raw_y[lo + t],
                        *noisy[t - affected],
                        *prediction[split][t],
                    )
                )
            if k == 1 or k % 150 == 0 or k == len(jobs):
                print(
                    f"{k}/{len(jobs)} episodes after {time.monotonic() - start_time:.1f}s",
                    flush=True,
                )
    frame = pd.DataFrame(episodes)
    frame.to_csv(out / "episodes.csv", index=False)
    pd.DataFrame(
        perturb_points,
        columns=[
            "split",
            "offset",
            "repetition",
            "sigma",
            "prediction_origin",
            "review_clock",
            "burst_affected_window",
            "actual_c4",
            "perturbed_prediction",
            "perturbed_AR",
            "perturbed_reconstructed_t2",
            "perturbed_reconstructed_t1",
            "clean_prediction",
            "clean_AR",
            "clean_reconstructed_t2",
            "clean_reconstructed_t1",
        ],
    ).to_csv(out / "perturbed_predictions.csv", index=False)
    pd.DataFrame(
        example,
        columns=[
            "chart",
            "origin",
            "review_clock",
            "disturbed_statistic",
            "clean_statistic",
            "limit",
            "warning",
        ],
    ).to_csv(out / "example.csv", index=False)
    frame.groupby(["split", "sigma", "chart"]).agg(
        runs=("timely_new", "size"),
        preactive=("preactive", "sum"),
        timely_new=("timely_new", "sum"),
        paired_quiet_hits=("paired_clean_quiet_hit", "sum"),
        clean_mae=("clean_mae", "mean"),
        noisy_mae=("noisy_mae", "mean"),
        clean_mse=("clean_mse", "mean"),
        noisy_mse=("noisy_mse", "mean"),
    ).reset_index().to_csv(out / "noise_summary.csv", index=False)
    pd.DataFrame(
        {
            "split": np.where(origin < TEST_START, "calibration", "test"),
            "origin": origin,
            "actual": raw_y[origin],
            "point": oracle,
        }
    ).to_csv(out / "clean_predictions.csv", index=False)
    (out / "checks.json").write_text(
        json.dumps(
            {
                "calibration_n": CAL_N,
                "test_predictions": TEST_N,
                "within_horizon_test_chart_updates": horizon,
                "seed": 42,
                "repeat_count": repeats,
                "episode_count": len(jobs),
                "run_seconds": time.monotonic() - start_time,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/TDWT.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/monitoring")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.workers <= CAL_N:
        parser.error("Choose a positive number of workers no larger than 235.")
    main(args.output.resolve(), args.workers, args.data.resolve())
    from monitoring_report import make_report, verify_monitoring

    make_report(args.output.resolve())
    verify_monitoring(args.output.resolve())
