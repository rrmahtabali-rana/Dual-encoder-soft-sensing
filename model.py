"""Model layers and causal feature construction from the Fortuna experiment."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

DEFAULT_FUSION_MODE = "gated"
SENSORS = [f"s{i}" for i in range(1, 8)]
Z95 = 1.959963984540054


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str))
    temporary.replace(path)


@dataclass
class FeatureSpec:
    sensor_lags: tuple = (1, 3, 8, 16)
    sensor_diffs: tuple = (1, 3, 8)
    sensor_rolls: tuple = (3, 5, 8)
    c4_lags: tuple = (1, 2, 3, 5, 8, 13, 21)
    c4_rolls: tuple = (3, 5, 8)
    c4_ewma: tuple = (5, 15, 30)
    c4_deltas: tuple = ((1, 2), (2, 3), (1, 5), (3, 8))
    delay: int = 3

    @property
    def sensor_names(self):
        names = SENSORS.copy()  # Original seven MUST remain the first channels.
        for name in SENSORS:
            names += [f"{name}_lag{k}" for k in self.sensor_lags]
            names += [f"{name}_diff{k}" for k in self.sensor_diffs]
            for k in self.sensor_rolls:
                names += [f"{name}_rmean{k}", f"{name}_rstd{k}"]
        return names

    @property
    def c4_names(self):
        names = [f"c4_lag{k}" for k in self.c4_lags]
        for k in self.c4_rolls:
            names += [f"c4_past_rmean{k}", f"c4_past_rstd{k}"]
        names += [f"c4_past_ewma{k}" for k in self.c4_ewma]
        names += [f"c4_delta{a}_{b}" for a, b in self.c4_deltas]
        return names

    @property
    def history(self):
        return max(
            *self.sensor_lags,
            *self.sensor_diffs,
            *self.sensor_rolls,
            *self.c4_lags,
            *self.c4_rolls,
            *(k for pair in self.c4_deltas for k in pair),
        )


@dataclass
class Config:
    window_size: int = 24
    stride: int = (
        2  # Training only. Validation/calibration/test always use every origin.
    )
    n_features: int = 118
    n_base_sensors: int = 7
    d_model: int = 32
    d_state: int = 4
    expand: int = 2
    n_fused_blocks: int = 1
    n_sensor_blocks: int = 1
    dropout_p: float = 0.2
    tcn_kernel_size: int = 3
    tcn_time_layers: int = 2
    tcn_sensor_layers: int = 1
    encoder_mode: str = "full"
    fusion_mode: str = "gated"
    sensor_fusion_weight: float = 0.6
    batch_size: int = 32
    lr: float = 0.0008
    weight_decay: float = 0.0002
    grad_clip: float = 1.0
    stage1_frac: float = (
        0.4  # Archived checkpoint field. The fixed training loop uses 60 epochs.
    )
    huber_delta: float = 1.0  # In train-standardized target units.


def read_data(path, sheet="0", header="auto"):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Supply the original TDWT.xlsx or an 8/9-column CSV."
        )
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(
            path, sheet_name=int(sheet) if sheet.isdigit() else sheet, header=None
        )
    else:
        df = pd.read_csv(path, header=None, sep=None, engine="python")
    df = df.dropna(how="all").dropna(axis=1, how="all")
    if len(df) < 1 or df.shape[1] not in (8, 9):
        raise ValueError(
            f"Expected 8 columns (s1..s7,c4) or 9 (time,s1..s7,c4), got {df.shape}."
        )
    # Only remove an explicit header; never silently delete an anomalous data row.
    first = pd.to_numeric(df.iloc[0, -8:], errors="coerce")
    if header == "yes" or (header == "auto" and first.isna().all()):
        df = df.iloc[1:]
    raw_ids = df.index.to_numpy()
    values = df.iloc[:, -8:].apply(pd.to_numeric, errors="raise").to_numpy(np.float64)
    if not np.isfinite(values).all():
        raise ValueError(
            "Nonfinite measurements found. Resolve them explicitly; this program does not interpolate or drop them."
        )
    if df.shape[1] == 9:
        times = df.iloc[:, 0].to_numpy()
        if (
            pd.Index(times).has_duplicates
            or not pd.Index(times).is_monotonic_increasing
        ):
            raise ValueError(
                "Time column must be strictly increasing. No sorting/shuffling of raw rows is allowed."
            )
    else:
        times = np.arange(len(df))
    return values[:, :7], values[:, 7], times, raw_ids


def sensor_features(x, spec):
    frame = pd.DataFrame(x, columns=SENSORS)
    columns = {c: frame[c] for c in SENSORS}
    for c in SENSORS:
        for k in spec.sensor_lags:
            columns[f"{c}_lag{k}"] = frame[c].shift(k)
        for k in spec.sensor_diffs:
            columns[f"{c}_diff{k}"] = frame[c] - frame[c].shift(k)
        for k in spec.sensor_rolls:
            columns[f"{c}_rmean{k}"] = frame[c].rolling(k).mean()
            columns[f"{c}_rstd{k}"] = frame[c].rolling(k).std(ddof=1)
    return pd.DataFrame(columns)[spec.sensor_names].to_numpy(np.float64)


def ewma_prefix(y, spans):
    return np.column_stack(
        [pd.Series(y).ewm(span=s, adjust=False).mean().to_numpy() for s in spans]
    )


def c4_features_numpy(history, rows, spec):
    """Reference implementation: history ends before the row being predicted."""
    history = np.asarray(history)
    rows = np.asarray(rows, dtype=int)
    if rows.min() < spec.history or rows.max() > len(history):
        raise ValueError("Insufficient supplied composition history.")
    result = [history[rows - k] for k in spec.c4_lags]
    for k in spec.c4_rolls:
        h = history[rows[:, None] - np.arange(1, k + 1)]
        result += [h.mean(1), h.std(1, ddof=1)]
    ewm = ewma_prefix(history, spec.c4_ewma)
    result += [ewm[rows - 1, i] for i in range(len(spec.c4_ewma))]
    result += [history[rows - a] - history[rows - b] for a, b in spec.c4_deltas]
    return np.stack(result, axis=-1)


def fit_scale(a):
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite scaler fitting values.")
    mean, std = a.mean(0), a.std(0)
    return mean, np.where(std > 1e-8, std, 1.0)


class Data:
    def __init__(self, x, y, spec, max_window=48, device="cpu"):
        self.spec, self.n = spec, len(y)
        self.train_end = int(self.n * 0.60)
        self.val_end = self.train_end + int(self.n * 0.15)
        self.cal_end = self.val_end + int(self.n * 0.10)
        self.start = spec.history + max_window - 1 + spec.delay - 1
        if self.train_end - self.start < 32 or self.n - self.cal_end < 10:
            raise ValueError(
                "Dataset too short for the common warm-up and chronological splits."
            )
        self.device = torch.device(device)
        self.y_np = np.asarray(y, np.float64)
        sf = sensor_features(x, spec)
        svalid = max(*spec.sensor_lags, *spec.sensor_diffs, *spec.sensor_rolls)
        self.sensor_mean, self.sensor_std = fit_scale(sf[svalid : self.train_end])
        cf = c4_features_numpy(
            y[: self.train_end], np.arange(spec.history, self.train_end), spec
        )
        self.c4_mean, self.c4_std = fit_scale(cf)
        self.y_mean, self.y_std = (
            float(y[: self.train_end].mean()),
            float(y[: self.train_end].std()),
        )
        if self.y_std <= 1e-8:
            raise ValueError("Training target is constant.")
        # Invalid warm-up entries never enter a window; zeroed for safe tensor storage.
        sf[:svalid] = self.sensor_mean
        self.sensor = torch.tensor(
            (sf - self.sensor_mean) / self.sensor_std,
            dtype=torch.float32,
            device=self.device,
        )
        self.y = torch.tensor(y, dtype=torch.float32, device=self.device)
        self.ewm = torch.tensor(
            ewma_prefix(y, spec.c4_ewma), dtype=torch.float32, device=self.device
        )
        self.cm = torch.tensor(self.c4_mean, dtype=torch.float32, device=self.device)
        self.cs = torch.tensor(self.c4_std, dtype=torch.float32, device=self.device)
        self.feature_names = spec.sensor_names + spec.c4_names

    def indices(self, split, stride=1):
        lo, hi = {
            "train": (self.start, self.train_end),
            "val": (self.train_end, self.val_end),
            "cal": (self.val_end, self.cal_end),
            "test": (self.cal_end, self.n),
        }[split]
        return np.arange(lo, hi, stride, dtype=np.int64)

    def composition(self, indexes, cutoff, predicted):
        """Only measured y at/before cutoff is read; later indices use estimates."""
        cap = cutoff.view(-1, *([1] * (indexes.ndim - 1)))
        safe = torch.minimum(indexes, cap)
        if torch.any(safe < 0):
            raise ValueError("Negative composition-history index.")
        values = self.y[safe]
        covered = indexes <= cap
        for j, value in enumerate(predicted, 1):
            mask = indexes == cap + j
            values = torch.where(
                mask, value.view(-1, *([1] * (indexes.ndim - 1))), values
            )
            covered = covered | mask
        if not bool(covered.all()):
            raise RuntimeError(
                "Unavailable target requested before it was reconstructed."
            )
        return values

    def window(self, origin, step, predicted, cfg):
        cutoff = origin - self.spec.delay
        target_index = cutoff + step + 1
        rows = (
            target_index[:, None]
            - torch.arange(cfg.window_size - 1, -1, -1, device=self.device)[None, :]
        )
        columns = [
            self.composition(rows - k, cutoff, predicted) for k in self.spec.c4_lags
        ]
        for k in self.spec.c4_rolls:
            indexes = rows[..., None] - torch.arange(1, k + 1, device=self.device)
            hist = self.composition(indexes, cutoff, predicted)
            avg = hist.mean(-1)
            # Tiny epsilon prevents undefined sqrt gradients for flat histories.
            var = ((hist - avg[..., None]) ** 2).sum(-1) / (k - 1)
            columns += [avg, torch.sqrt(var + 1e-12)]
        last = rows - 1
        safe_last = torch.minimum(last, cutoff[:, None])
        e = self.ewm[safe_last]
        for j, value in enumerate(predicted, 1):
            alpha = e.new_tensor([2 / (s + 1) for s in self.spec.c4_ewma])
            updated = alpha * value[:, None, None] + (1 - alpha) * e
            e = torch.where((last >= cutoff[:, None] + j)[..., None], updated, e)
        columns += [e[..., j] for j in range(len(self.spec.c4_ewma))]
        for a, b in self.spec.c4_deltas:
            columns += [
                self.composition(rows - a, cutoff, predicted)
                - self.composition(rows - b, cutoff, predicted)
            ]
        cf = (torch.stack(columns, -1) - self.cm) / self.cs
        return torch.cat([self.sensor[rows], cf], -1)

    def rollout(self, model, origin, cfg, trace=False):
        """Three connected model calls. Ground-truth labels never enter feedback."""
        origin = torch.as_tensor(origin, dtype=torch.long, device=self.device)
        predicted, means, variances, inputs = [], [], [], []
        for step in range(self.spec.delay):
            window = self.window(origin, step, predicted, cfg)
            mu, logvar = model(window)
            if not torch.isfinite(mu).all() or not torch.isfinite(logvar).all():
                raise FloatingPointError(
                    "Nonfinite network output during recursive rollout."
                )
            means.append(mu)
            variances.append(logvar.clamp(-10, 6).exp())
            predicted.append(mu * self.y_std + self.y_mean)  # Raw C4 units, no detach.
            if trace:
                inputs.append(window)
        return torch.stack(means, 1), torch.stack(variances, 1), inputs

    def scaler_state(self):
        return {
            "sensor_mean": self.sensor_mean.tolist(),
            "sensor_std": self.sensor_std.tolist(),
            "c4_mean": self.c4_mean.tolist(),
            "c4_std": self.c4_std.tolist(),
            "y_mean": self.y_mean,
            "y_std": self.y_std,
            "feature_names": self.feature_names,
        }


# Architecture source SHA256: 501e0adddeb464879cd4e7a6d492522e49f19a9e23f2857d018cf8b1a5072a00
class SelectiveSSM(nn.Module):
    """Selective state-space recurrence used in the archived model."""

    def __init__(self, d_model: int, d_state: int):
        super().__init__()
        self.d_state = d_state
        self.A_log = nn.Parameter(torch.randn(d_model, d_state) * 0.02)
        self.B_proj = nn.Linear(d_model, d_state, bias=False)
        self.C_proj = nn.Linear(d_model, d_state, bias=False)
        self.dt_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.Softplus())
        self.D = nn.Parameter(torch.ones(d_model))

    def _scan(
        self, x: torch.Tensor, dt: torch.Tensor, Bx: torch.Tensor, Cx: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        A = -torch.exp(self.A_log)
        h = torch.zeros(
            batch_size, d_model, self.d_state, device=x.device, dtype=x.dtype
        )
        ys = []
        for t in range(seq_len):
            dt_t = dt[:, t, :].unsqueeze(-1)
            A_bar = torch.exp(dt_t * A.unsqueeze(0))
            B_bar = dt_t * Bx[:, t, :].unsqueeze(1)
            h = A_bar * h + B_bar
            y_t = (h * Cx[:, t, :].unsqueeze(1)).sum(-1)
            ys.append(y_t)
        return torch.stack(ys, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = self.dt_proj(x)
        Bx = self.B_proj(x)
        Cx = self.C_proj(x)
        y = self._scan(x, dt, Bx, Cx)
        return y + self.D * x


class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int, expand: int, dropout_p: float):
        super().__init__()
        d_inner = d_model * expand
        self.norm1 = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_inner * 2)
        self.ssm = SelectiveSSM(d_inner, d_state)
        self.out_proj = nn.Linear(d_inner, d_model)
        self.dropout = nn.Dropout(dropout_p)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        gate, x_main = self.in_proj(x).chunk(2, dim=-1)
        x_main = F.silu(gate) * x_main
        x_main = self.ssm(x_main)
        x_main = self.out_proj(x_main)
        x = residual + self.dropout(x_main)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, : -self.chomp_size].contiguous()


class TemporalConvBlock(nn.Module):
    def __init__(
        self, channels: int, kernel_size: int, dilation: int, dropout_p: float
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size, padding=padding, dilation=dilation
        )
        self.chomp1 = Chomp1d(padding)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout_p)
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size, padding=padding, dilation=dilation
        )
        self.chomp2 = Chomp1d(padding)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout_p)
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.act1(out)
        out = self.drop1(out)
        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.act2(out)
        out = self.drop2(out)
        return self.norm(out + x)


class TCNStack(nn.Module):
    def __init__(
        self, channels: int, dropout_p: float, kernel_size: int = 3, n_layers: int = 3
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                TemporalConvBlock(
                    channels, kernel_size, dilation=2**i, dropout_p=dropout_p
                )
                for i in range(n_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class TemporalTCNPool(nn.Module):
    def __init__(
        self, d_model: int, dropout_p: float, kernel_size: int = 3, n_layers: int = 3
    ):
        super().__init__()
        self.tcn = TCNStack(
            d_model, dropout_p=dropout_p, kernel_size=kernel_size, n_layers=n_layers
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = h.transpose(1, 2)
        out = self.tcn(x).transpose(1, 2)
        return self.norm(self.dropout(out[:, -1, :]))


class FeatureSequenceTCNEncoder(nn.Module):
    def __init__(
        self, d_model: int, dropout_p: float, kernel_size: int = 3, n_layers: int = 3
    ):
        super().__init__()
        self.tcn = TCNStack(
            d_model, dropout_p=dropout_p, kernel_size=kernel_size, n_layers=n_layers
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = h.transpose(1, 2)
        out = self.tcn(x).transpose(1, 2)
        return self.norm(self.dropout(out[:, -1, :]))


class FeatureAggregatorTCN(nn.Module):
    def __init__(
        self, d_model: int, dropout_p: float, kernel_size: int = 3, n_layers: int = 2
    ):
        super().__init__()
        self.tcn = TCNStack(
            d_model, dropout_p=dropout_p, kernel_size=kernel_size, n_layers=n_layers
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, feature_tokens: torch.Tensor) -> torch.Tensor:
        x = feature_tokens.transpose(1, 2)
        out = self.tcn(x).transpose(1, 2)
        return self.norm(self.dropout(out[:, -1, :]))


# =============================================================================
# Fixed dual-encoder architecture
# =============================================================================


class BetterC4Net(nn.Module):
    """Gated dual-encoder predictor used in the fixed experiment."""

    def __init__(self, cfg: Config):
        super().__init__()
        d_model = cfg.d_model
        self.encoder_mode = cfg.encoder_mode
        self.n_base_sensors = int(cfg.n_base_sensors)
        self.dropout_p = cfg.dropout_p
        self.fusion_mode = getattr(cfg, "fusion_mode", DEFAULT_FUSION_MODE)
        self.sensor_fusion_weight = float(getattr(cfg, "sensor_fusion_weight", 0.6))

        self.fused_input = nn.Linear(cfg.n_features, d_model)
        self.fused_blocks = nn.ModuleList(
            [
                MambaBlock(d_model, cfg.d_state, cfg.expand, cfg.dropout_p)
                for _ in range(cfg.n_fused_blocks)
            ]
        )
        self.fused_tcn_pool = TemporalTCNPool(
            d_model,
            cfg.dropout_p,
            kernel_size=cfg.tcn_kernel_size,
            n_layers=cfg.tcn_time_layers,
        )

        self.feature_input = nn.Linear(1, d_model)
        self.feature_blocks = nn.ModuleList(
            [
                MambaBlock(d_model, cfg.d_state, cfg.expand, cfg.dropout_p)
                for _ in range(cfg.n_sensor_blocks)
            ]
        )
        self.feature_seq_tcn = FeatureSequenceTCNEncoder(
            d_model,
            cfg.dropout_p,
            kernel_size=cfg.tcn_kernel_size,
            n_layers=cfg.tcn_time_layers,
        )
        self.feature_agg_tcn = FeatureAggregatorTCN(
            d_model,
            cfg.dropout_p,
            kernel_size=cfg.tcn_kernel_size,
            n_layers=cfg.tcn_sensor_layers,
        )

        self.sensor_proj = nn.Linear(d_model, d_model)
        self.fusion_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        fusion_in = d_model

        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout_p),
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(cfg.dropout_p)
        self.head_mu = nn.Linear(d_model, 1)
        self.head_lv = nn.Linear(d_model, 1)

    def encode_time(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fused_input(x)
        for block in self.fused_blocks:
            h = block(h)
        return self.fused_tcn_pool(h)

    def encode_sensors(self, x: torch.Tensor) -> torch.Tensor:
        x_base = x[:, :, : self.n_base_sensors]
        batch_size, window_size, n_features = x_base.shape
        feature_seq = x_base.transpose(1, 2).unsqueeze(-1)
        feature_seq = feature_seq.reshape(batch_size * n_features, window_size, 1)
        h = self.feature_input(feature_seq)
        for block in self.feature_blocks:
            h = block(h)
        feature_tokens = self.feature_seq_tcn(h)
        feature_tokens = feature_tokens.view(batch_size, n_features, -1)
        return self.feature_agg_tcn(feature_tokens)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t_ctx = self.encode_time(x)
        s_ctx = self.encode_sensors(x)
        gate = self.fusion_gate(torch.cat([t_ctx, s_ctx], dim=-1))
        combined = t_ctx + self.sensor_fusion_weight * gate * self.sensor_proj(s_ctx)

        pooled = self.fusion(combined)
        pooled = self.dropout(self.final_norm(pooled))
        mu = self.head_mu(pooled).squeeze(-1)
        log_var = self.head_lv(pooled).squeeze(-1)
        return mu, log_var


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def metrics(y, mu, variance=None):
    y, mu = np.asarray(y, np.float64), np.asarray(mu, np.float64)
    if len(y) != len(mu) or len(y) < 2 or not np.isfinite(mu).all():
        raise ValueError("Invalid predictions or target alignment.")
    error = y - mu
    mse = float(np.mean(error**2))
    target_variance = float(np.mean((y - y.mean()) ** 2))
    if target_variance <= 0:
        raise ValueError("Evaluation target is constant.")
    result = {
        "n": len(y),
        "MSE": mse,
        "RMSE": math.sqrt(mse),
        "MAE": float(np.mean(abs(error))),
        "R2": 1 - mse / target_variance,
        "target_variance": target_variance,
    }
    if variance is not None:
        variance = np.asarray(variance, np.float64)
        if (
            variance.shape != y.shape
            or not np.isfinite(variance).all()
            or np.any(variance <= 0)
        ):
            raise ValueError("Invalid predictive variances.")
        half_width = Z95 * np.sqrt(variance)
        result.update(
            {
                "Gaussian_NLL_full": float(
                    np.mean(
                        0.5 * (np.log(2 * math.pi * variance) + error**2 / variance)
                    )
                ),
                "PICP95": float(np.mean(abs(error) <= half_width)),
                "MPIW95": float(np.mean(2 * half_width)),
            }
        )
    return result


def set_mc_dropout(model, enabled):
    model.eval()  # BatchNorm MUST stay in eval mode during MC dropout.
    if enabled:
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.train()


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def clone_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
