from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import copy
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import point as exp
from inputs import inference_data

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("FORTUNA_UQ_DIR", ROOT / "runs/uncertainty")).resolve()
SEEDS = [42, 43, 44]


def write(path, obj):
    exp.core.write_json(path, obj)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_model(seed, uq=True):
    source = (
        OUT / f"seed{seed}/variance_model.pt"
        if uq
        else exp.OUT / f"downstream/AR_dual_encoder_seed{seed}/selected.pt"
    )
    st = torch.load(source, map_location="cpu", weights_only=False)
    m = exp.Downstream(exp.core.Config(**st["config"]), st["scalers"], st["coef"])
    m.load_state_dict(st["model"])
    m.eval()
    return st, m


@torch.no_grad()
def features_and_mean(model, X, ids):
    features = []
    mus = []

    def hook(module, inp):
        features.append(inp[0].detach().clone())

    h = model.network.head_lv.register_forward_pre_hook(hook)
    for batch in np.array_split(ids, math.ceil(len(ids) / 128)):
        mu, _ = model(X[batch])
        mus.append(mu.detach())
    h.remove()
    return torch.cat(features), torch.cat(mus)


def train_variance(seed, epochs):
    folder = OUT / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "variance_model.pt").exists():
        return
    d, X, Y, _scale = exp.load_static()
    tr = np.flatnonzero(d["split"] == "train")
    va = np.flatnonzero(d["split"] == "validation")
    st, model = state_model(seed, uq=False)
    Htr, Mtr = features_and_mean(model, X, tr)
    Hva, Mva = features_and_mean(model, X, va)
    # Frozen deterministic means and features. Train the existing linear variance head only.
    errtr = (Y[tr] - Mtr).square().detach()
    errva = (Y[va] - Mva).square().detach()
    exp.core.seed_everything(6000 + seed)
    head = nn.Linear(Htr.shape[1], 1)
    nn.init.zeros_(head.weight)
    nn.init.constant_(head.bias, float(torch.log(errtr.mean().clamp_min(1e-7))))
    opt = torch.optim.AdamW(head.parameters(), lr=0.03, weight_decay=0.001)
    history = []
    best = math.inf
    selected = None
    epoch_best = 0
    for epoch in range(1, epochs + 1):
        lv = head(Htr).squeeze(-1).clamp(-12, 4)
        loss = 0.5 * (lv + errtr * torch.exp(-lv)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            vl = head(Hva).squeeze(-1).clamp(-12, 4)
            val = float((0.5 * (vl + errva * torch.exp(-vl))).mean())
        history.append(
            {
                "epoch": epoch,
                "train_NLL_standardized_without_constant": float(loss.detach()),
                "validation_NLL_standardized_without_constant": val,
            }
        )
        if val < best:
            best = val
            selected = copy.deepcopy(head.state_dict())
            epoch_best = epoch
    model.network.head_lv.load_state_dict(selected)
    _Hafter, Mafter = features_and_mean(model, X, va)
    assert torch.equal(Mafter, Mva)
    original = st["model"]
    for name, value in model.state_dict().items():
        if not name.startswith("network.head_lv."):
            assert torch.equal(value, original[name]), name
    payload = copy.deepcopy(st)
    payload["model"] = exp.core.clone_state(model)
    payload["variance_training"] = {
        "epochs": epochs,
        "selected_epoch": epoch_best,
        "selected_by": "minimum validation Gaussian NLL",
        "optimizer": "AdamW, full batch",
        "lr": 0.03,
        "weight_decay": 0.001,
        "trainable_parameters": 33,
        "all_mean_parameters_frozen": True,
        "mean_unchanged_exactly": True,
        "variance_bounds_standardized_log": [-12, 4],
    }
    torch.save(payload, folder / "variance_model.pt")
    pd.DataFrame(history).to_csv(folder / "variance_training_history.csv", index=False)
    write(folder / "variance_selection.json", payload["variance_training"])
    print(
        f"VAR seed={seed} completed {epochs} epochs, selected={epoch_best}, val_NLL={best:.6f}; point weights unchanged",
        flush=True,
    )


def generator_setup():
    st = torch.load(
        exp.OUT / "generators/final_generator/model.pt",
        map_location="cpu",
        weights_only=False,
    )
    x, y, _, _ = exp.core.read_data(exp.SOURCE)
    data = inference_data(x, y, st["scalers"])
    model = exp.core.BetterC4Net(exp.core.Config(**st["config"]))
    model.load_state_dict(st["model"])
    model.eval()
    return st, data, model


def generator_window(data, model, origins, cfg):
    origins = torch.as_tensor(origins, dtype=torch.long)
    previous = []
    recon = []
    for step in range(2):
        window = data.window(origins, step, previous, cfg)
        mu, _ = model(window)
        previous.append(mu * data.y_std + data.y_mean)
        recon.append(previous[-1])
    return data.window(origins, 2, previous, cfg), torch.stack(recon, 1)


def transform_window(window, data, scale):
    raw = window.numpy().astype(np.float64)
    raw[:, :, :98] = raw[:, :, :98] * data.sensor_std + data.sensor_mean
    raw[:, :, 98:] = raw[:, :, 98:] * data.c4_std + data.c4_mean
    return torch.tensor(
        (raw - np.asarray(scale["mean"])) / np.asarray(scale["std"]),
        dtype=torch.float32,
    )


@torch.no_grad()
def evaluate_fixed():
    """Reproduce the published full-pipeline 95% interval for each fixed seed."""
    windows, X, _, scale = exp.load_static()
    origins = windows["origins"]
    eligible = (origins >= 1797) & (origins <= 2031)
    ids = np.flatnonzero(eligible | (windows["split"] == "test"))
    cal = eligible[ids]
    test = windows["split"][ids] == "test"
    assert cal.sum() == 235 and test.sum() == 360
    states = [state_model(seed)[1] for seed in SEEDS]
    point_predictions = []
    for model in states:
        batches = np.array_split(ids, math.ceil(len(ids) / 128))
        values = [
            model(X[idx])[0].numpy() * scale["y_std"] + scale["y_mean"]
            for idx in batches
        ]
        point_predictions.append(np.concatenate(values).astype(float))
        exp.core.set_mc_dropout(model, True)
    state, data, generator = generator_setup()
    exp.core.set_mc_dropout(generator, True)
    cfg = exp.core.Config(**state["config"])
    draws = np.empty((len(SEEDS), 64, len(ids)), dtype=np.float32)
    variances = np.empty_like(draws)
    for draw in range(64):
        exp.core.seed_everything(20261117 + draw)
        for offset in range(0, len(ids), 96):
            block = slice(offset, offset + 96)
            idx = ids[block]
            window, _ = generator_window(data, generator, origins[idx], cfg)
            inputs = transform_window(window, data, scale)
            for i, model in enumerate(states):
                mu, lv = model(inputs)
                draws[i, draw, block] = mu.numpy() * scale["y_std"] + scale["y_mean"]
                variances[i, draw, block] = (
                    lv.clamp(-12, 4).exp().numpy() * scale["y_std"] ** 2
                )
                # Preserve the original dropout-mask sequence for the next seed/batch.
                # The historical evaluation also made a pass with the deterministic input.
                model(X[idx])
        if (draw + 1) % 8 == 0:
            print(f"Dropout passes: {draw + 1}/64", flush=True)
    actual = windows["target"][ids]
    results = []
    for i, seed in enumerate(SEEDS):
        pred = point_predictions[i]
        samples = draws[i].astype(float)
        interval_scale = np.sqrt(
            np.maximum(
                variances[i].mean(axis=0).astype(float)
                + samples.var(axis=0, ddof=1)
                + (samples.mean(axis=0) - pred) ** 2,
                1e-12,
            )
        )
        scores = abs(actual[cal] - pred[cal]) / interval_scale[cal]
        q = float(np.sort(scores)[math.ceil((len(scores) + 1) * 0.95) - 1])
        half = q * interval_scale
        low, high = pred - half, pred + half
        result = exp.core.metrics(actual[test], pred[test])
        results.append(
            dict(
                seed=seed,
                **result,
                PICP=float(
                    np.mean((actual[test] >= low[test]) & (actual[test] <= high[test]))
                ),
                MPIW=float(2 * half[test].mean()),
                q95=q,
            )
        )
        predictions = pd.DataFrame(
            {
                "origin": origins[ids],
                "actual": actual,
                "forecast": pred,
                "lower95": low,
                "upper95": high,
                "split": np.where(cal, "calibration", "test"),
            }
        )
        predictions.to_csv(OUT / f"seed{seed}/predictions.csv", index=False)
    return pd.DataFrame(results)
