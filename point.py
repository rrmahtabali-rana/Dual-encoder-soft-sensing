from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

import model as core

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("FORTUNA_POINT_DIR", ROOT / "runs/point")).resolve()
SOURCE = Path(os.environ.get("FORTUNA_DATA", ROOT / "data/TDWT.xlsx")).resolve()
EPOCHS = 60
FIRST = 480
CUTS = (1436, 1795, 2034, 2394)
SPEC = core.FeatureSpec()


def write(p, x):
    core.write_json(p, x)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def configure():
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def base_config():
    return core.Config()


class PrefixData(core.Data):
    """Use explicit prefix boundaries and fit every scaler on the fit prefix only."""

    def __init__(self, x, y, train_end, val_end):
        super().__init__(x, y, SPEC, max_window=48, device="cpu")
        self.train_end, self.val_end = train_end, val_end
        sf = core.sensor_features(x, SPEC)
        valid = max(*SPEC.sensor_lags, *SPEC.sensor_diffs, *SPEC.sensor_rolls)
        self.sensor_mean, self.sensor_std = core.fit_scale(sf[valid:train_end])
        cf = core.c4_features_numpy(
            y[:train_end], np.arange(SPEC.history, train_end), SPEC
        )
        self.c4_mean, self.c4_std = core.fit_scale(cf)
        self.y_mean = float(np.mean(y[:train_end]))
        self.y_std = float(np.std(y[:train_end]))
        sf[:valid] = self.sensor_mean
        self.sensor = torch.tensor(
            (sf - self.sensor_mean) / self.sensor_std, dtype=torch.float32
        )
        self.cm = torch.tensor(self.c4_mean, dtype=torch.float32)
        self.cs = torch.tensor(self.c4_std, dtype=torch.float32)


def evaluate_generator(model, data, origins, cfg):
    model.eval()
    means = []
    with torch.no_grad():
        for lo in range(0, len(origins), 64):
            mu, _, _ = data.rollout(model, origins[lo : lo + 64], cfg)
            means.append(mu.numpy() * data.y_std + data.y_mean)
    return np.concatenate(means)


def generator_job(job):
    configure()
    name, start, end, seed = job
    folder = OUT / "generators" / name
    folder.mkdir(parents=True, exist_ok=True)
    selected = folder / "model.pt"
    if selected.exists() and (folder / "completed.json").exists():
        return {"name": name, "cached": True}
    x, y, _, _ = core.read_data(SOURCE)
    # First block's t-3 measurement is the last label usable for checkpoint choice.
    available_end = start - 2
    fit_end = available_end - max(80, int(0.1 * available_end))
    data = PrefixData(x, y, fit_end, available_end)
    cfg = base_config()
    core.seed_everything(seed)
    model = core.BetterC4Net(cfg)
    for p in model.head_lv.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, EPOCHS, eta_min=cfg.lr * 0.05
    )
    history = []
    best = math.inf
    weights = torch.tensor([0.25, 0.5, 1.0])
    for epoch in range(1, EPOCHS + 1):
        tic = time.time()
        model.train()
        loss_sum = 0.0
        n = 0
        origins = np.random.permutation(np.arange(data.start, fit_end, 2))
        for lo in range(0, len(origins), cfg.batch_size):
            idx = torch.tensor(origins[lo : lo + cfg.batch_size])
            mu, _, _ = data.rollout(model, idx, cfg)
            target = (
                data.y[idx[:, None] - 2 + torch.arange(3)] - data.y_mean
            ) / data.y_std
            loss = (F.huber_loss(mu, target, reduction="none") * weights).sum(
                1
            ).mean() / weights.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.detach()) * len(idx)
            n += len(idx)
        scheduler.step()
        rng = core.rng_state()
        val = evaluate_generator(
            model, data, np.arange(fit_end + 2, available_end), cfg
        )[:, -1]
        core.restore_rng(rng)
        score = core.metrics(y[fit_end + 2 : available_end], val)
        rec = {
            "epoch": epoch,
            "loss": loss_sum / n,
            "val_RMSE": score["RMSE"],
            "seconds": time.time() - tic,
        }
        history.append(rec)
        if score["RMSE"] < best:
            best = score["RMSE"]
            torch.save(
                {
                    "model": core.clone_state(model),
                    "config": asdict(cfg),
                    "scalers": data.scaler_state(),
                    "seed": seed,
                    "selected_epoch": epoch,
                    "fit_end_exclusive": fit_end,
                    "selection_end_exclusive": available_end,
                    "origins": [start, end],
                    "validation": score,
                    "architecture": "old cell-11 gated dual encoder without AR skip",
                },
                selected,
            )
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        write(
            folder / "progress.json",
            {"epoch": epoch, "epochs": EPOCHS, "best_val_RMSE": best},
        )
        print(
            f"GEN {name} {epoch}/{EPOCHS} val={score['RMSE']:.6f} best={best:.6f} {rec['seconds']:.1f}s",
            flush=True,
        )
    write(
        folder / "completed.json",
        {"epochs_completed": EPOCHS, "checkpoint_sha256": digest(selected)},
    )
    return {"name": name, "best_internal_validation_RMSE": best}


def generated_dataset(jobs):
    x, y, times, _ = core.read_data(SOURCE)
    all_x = []
    all_o = []
    all_r = []
    provenance = []
    cfg = base_config()
    for name, start, end, seed in jobs:
        p = OUT / "generators" / name / "model.pt"
        state = torch.load(p, weights_only=False)
        data = PrefixData(
            x, y, state["fit_end_exclusive"], state["selection_end_exclusive"]
        )
        model = core.BetterC4Net(cfg)
        model.load_state_dict(state["model"])
        model.eval()
        origins = np.arange(start, end)
        assert state["selection_end_exclusive"] - 1 <= start - 3
        with torch.no_grad():
            for lo in range(0, len(origins), 64):
                ix = torch.tensor(origins[lo : lo + 64])
                mu, _, windows = data.rollout(model, ix, cfg, trace=True)
                raw = windows[-1].numpy()
                raw[:, :, :98] = raw[:, :, :98] * data.sensor_std + data.sensor_mean
                raw[:, :, 98:] = raw[:, :, 98:] * data.c4_std + data.c4_mean
                all_x.append(raw)
                all_o.append(ix.numpy())
                all_r.append(mu.numpy() * data.y_std + data.y_mean)
        provenance.append(
            {
                "generator": name,
                "origin_start": start,
                "origin_end_exclusive": end,
                "fit_end_exclusive": state["fit_end_exclusive"],
                "selection_end_exclusive": state["selection_end_exclusive"],
                "checkpoint_sha256": digest(p),
                "selected_epoch": state["selected_epoch"],
            }
        )
    origins = np.concatenate(all_o)
    features = np.concatenate(all_x)
    recon = np.concatenate(all_r)
    labels = y[origins]
    split = np.where(
        origins < CUTS[0],
        "train",
        np.where(
            origins < CUTS[1],
            "validation",
            np.where(origins < CUTS[2], "calibration", "test"),
        ),
    )
    # At first validation clock 1436, the latest measurable training label is 1433.
    split[(origins >= CUTS[0] - 2) & (origins < CUTS[0])] = "embargo"
    np.savez_compressed(
        OUT / "reconstructed_windows.npz",
        windows=features,
        origins=origins,
        target=labels,
        split=split,
        reconstructed_t_minus_2=recon[:, 0],
        reconstructed_t_minus_1=recon[:, 1],
        generator_current_prediction=recon[:, 2],
        feature_names=np.array(SPEC.sensor_names + SPEC.c4_names),
    )
    frame = pd.DataFrame(
        features[:, -1, :].astype(np.float64), columns=SPEC.sensor_names + SPEC.c4_names
    )
    frame.insert(0, "split", split)
    frame.insert(0, "origin_zero_based", origins)
    frame["target_c4"] = labels
    frame.to_csv(OUT / "reconstructed_final_row_features.csv", index=False)
    trace = pd.DataFrame(
        {
            "origin_zero_based": origins,
            "source_row_id": times[origins],
            "split": split,
            "measured_cutoff_index": origins - 3,
            "measured_c4_t_minus_3": y[origins - 3],
            "reconstructed_c4_t_minus_2": recon[:, 0].astype(np.float64),
            "reconstructed_c4_t_minus_1": recon[:, 1].astype(np.float64),
            "generator_current_prediction": recon[:, 2].astype(np.float64),
            "target_c4": labels,
        }
    )
    trace.to_csv(OUT / "reconstruction_trace.csv", index=False)
    write(OUT / "reconstruction_provenance.json", provenance)
    write(
        OUT / "reconstruction_quality.json",
        {
            s: {
                "t_minus_2": core.metrics(
                    y[origins[split == s] - 2], recon[split == s, 0]
                ),
                "t_minus_1": core.metrics(
                    y[origins[split == s] - 1], recon[split == s, 1]
                ),
                "current_generator": core.metrics(
                    labels[split == s], recon[split == s, 2]
                ),
            }
            for s in np.unique(split)
        },
    )
    # Poison unavailable C4 for one origin: every input and prediction must be invariant.
    state = torch.load(
        OUT / "generators" / jobs[-1][0] / "model.pt", weights_only=False
    )
    data = PrefixData(
        x, y, state["fit_end_exclusive"], state["selection_end_exclusive"]
    )
    model = core.BetterC4Net(cfg)
    model.load_state_dict(state["model"])
    model.eval()
    origin = 2050
    with torch.no_grad():
        before, _, wi = data.rollout(model, [origin], cfg, True)
        data.y[origin - 2 :] = 12345.0
        data.ewm[origin - 2 :] = -9999.0
        after, _, wj = data.rollout(model, [origin], cfg, True)
    assert torch.equal(before, after)
    assert all(torch.equal(a, b) for a, b in zip(wi, wj))
    assert np.isfinite(features).all()
    assert np.max(np.abs(features[:, -1, 98] - recon[:, 1])) < 2e-6
    assert np.max(np.abs(features[:, -1, 99] - recon[:, 0])) < 2e-6
    assert np.max(np.abs(features[:, -1, 100] - y[origins - 3])) < 2e-6
    write(
        OUT / "causality_checks.json",
        {
            "unavailable_C4_poison_invariance": True,
            "lag1_equals_reconstructed_t_minus_1": True,
            "lag2_equals_reconstructed_t_minus_2": True,
            "lag3_equals_measured_t_minus_3": True,
            "all_generator_selection_labels_known_at_block_start": True,
            "input_shape": list(features.shape),
            "counts": {s: int(sum(split == s)) for s in np.unique(split)},
            "training_warmup": FIRST,
            "dataset_sha256": digest(SOURCE),
        },
    )


def load_static():
    d = np.load(OUT / "reconstructed_windows.npz")
    train = d["split"] == "train"
    # Last-row training statistics avoid fitting on overlapping repeated rows.
    mean, std = core.fit_scale(d["windows"][train, -1, :])
    ym = float(d["target"][train].mean())
    ys = float(d["target"][train].std())
    X = torch.tensor((d["windows"] - mean) / std, dtype=torch.float32)
    target = torch.tensor((d["target"] - ym) / ys, dtype=torch.float32)
    return d, X, target, {"mean": mean, "std": std, "y_mean": ym, "y_std": ys}


class Downstream(nn.Module):
    def __init__(self, cfg, scale, coef=None):
        super().__init__()
        self.network = core.BetterC4Net(cfg)
        self.has_ar = coef is not None
        self.register_buffer("lag_index", torch.tensor([98 + i for i in range(7)]))
        self.register_buffer(
            "lag_mean",
            torch.tensor(np.asarray(scale["mean"])[98:105], dtype=torch.float32),
        )
        self.register_buffer(
            "lag_std",
            torch.tensor(np.asarray(scale["std"])[98:105], dtype=torch.float32),
        )
        self.register_buffer("ym", torch.tensor(scale["y_mean"], dtype=torch.float32))
        self.register_buffer("ys", torch.tensor(scale["y_std"], dtype=torch.float32))
        self.register_buffer(
            "coef",
            torch.tensor(np.zeros(8) if coef is None else coef, dtype=torch.float32),
        )
        if self.has_ar:
            nn.init.zeros_(self.network.head_mu.weight)
            nn.init.zeros_(self.network.head_mu.bias)

    def forward(self, x):
        mu, lv = self.network(x)
        if self.has_ar:
            lags = x[:, -1, self.lag_index] * self.lag_std + self.lag_mean
            baseline = self.coef[0] + lags @ self.coef[1:]
            mu = mu + (baseline - self.ym) / self.ys
        return mu, lv


def static_predict(model, X, ids, scale, mc=0, seed=123):
    core.seed_everything(seed)
    core.set_mc_dropout(model, mc > 0)
    means = []
    variances = []
    with torch.no_grad():
        for k in range(max(1, mc)):
            a = []
            b = []
            for lo in range(0, len(ids), 128):
                mu, lv = model(X[ids[lo : lo + 128]])
                a.append(mu.numpy() * scale["y_std"] + scale["y_mean"])
                b.append(lv.clamp(-10, 6).exp().numpy() * scale["y_std"] ** 2)
            means.append(np.concatenate(a))
            variances.append(np.concatenate(b))
    model.eval()
    means = np.array(means)
    variances = np.array(variances)
    return means.mean(0), variances.mean(0) + means.var(0)


def fit_ridge(a, y, alpha=0.001):
    a = np.column_stack([np.ones(len(a)), a])
    penalty = np.eye(a.shape[1]) * alpha
    penalty[0, 0] = 0
    return np.linalg.solve(a.T @ a + penalty, a.T @ y)


def downstream_job(job):
    configure()
    name, cfg_dict, use_ar, seed = job
    folder = OUT / "downstream" / f"{name}_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "selected.pt").exists() and (folder / "completed.json").exists():
        return json.loads((folder / "selection.json").read_text())
    d, X, Y, scale = load_static()
    cfg = core.Config(**cfg_dict)
    tr = np.flatnonzero(d["split"] == "train")
    va = np.flatnonzero(d["split"] == "validation")
    coef = fit_ridge(d["windows"][tr, -1, 98:105], d["target"][tr]) if use_ar else None
    core.seed_everything(seed)
    model = Downstream(cfg, scale, coef)
    for p in model.network.head_lv.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, EPOCHS, eta_min=cfg.lr * 0.05
    )
    history = []
    best = math.inf
    payload = None
    for epoch in range(1, EPOCHS + 1):
        tic = time.time()
        model.train()
        losses = 0.0
        count = 0
        for ids in np.array_split(
            np.random.permutation(tr), math.ceil(len(tr) / cfg.batch_size)
        ):
            mu, _ = model(X[ids])
            loss = F.huber_loss(mu, Y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses += float(loss.detach()) * len(ids)
            count += len(ids)
        scheduler.step()
        rng = core.rng_state()
        val, _ = static_predict(model, X, va, scale)
        core.restore_rng(rng)
        score = core.metrics(d["target"][va], val)
        history.append(
            {
                "epoch": epoch,
                "Huber_loss": losses / count,
                "val_RMSE": score["RMSE"],
                "seconds": time.time() - tic,
            }
        )
        if score["RMSE"] < best:
            best = score["RMSE"]
            payload = {
                "model": core.clone_state(model),
                "config": cfg_dict,
                "use_ar": use_ar,
                "coef": None if coef is None else coef.tolist(),
                "scalers": {
                    k: v.tolist() if isinstance(v, np.ndarray) else v
                    for k, v in scale.items()
                },
                "epoch": epoch,
                "validation": score,
                "name": name,
                "seed": seed,
                "architecture": "frozen reconstructor + downstream " + name,
            }
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        write(
            folder / "progress.json",
            {"epoch": epoch, "epochs": EPOCHS, "best_val_RMSE": best},
        )
        print(
            f"DOWN {name} seed={seed} {epoch}/{EPOCHS} val={score['RMSE']:.6f} best={best:.6f}",
            flush=True,
        )
    torch.save(payload, folder / "selected.pt")
    record = {k: v for k, v in payload.items() if k not in ["model", "scalers"]}
    write(folder / "selection.json", record)
    write(
        folder / "completed.json",
        {
            "epochs_completed": EPOCHS,
            "checkpoint_sha256": digest(folder / "selected.pt"),
        },
    )
    return record
