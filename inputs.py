"""Construct generator inputs with its saved training scalers."""

import numpy as np
import torch

import model as core


def inference_data(x, y, scalers):
    data = core.Data.__new__(core.Data)
    data.spec = core.FeatureSpec()
    data.device = torch.device("cpu")
    data.n = len(y)
    data.y_mean = float(scalers["y_mean"])
    data.y_std = float(scalers["y_std"])
    for name in ["sensor_mean", "sensor_std", "c4_mean", "c4_std"]:
        setattr(data, name, np.asarray(scalers[name], dtype=np.float64))
    sf = core.sensor_features(x, data.spec)
    sf[:16] = data.sensor_mean
    data.sensor = torch.tensor(
        (sf - data.sensor_mean) / data.sensor_std, dtype=torch.float32
    )
    data.y = torch.tensor(y, dtype=torch.float32)
    data.ewm = torch.tensor(core.ewma_prefix(y, data.spec.c4_ewma), dtype=torch.float32)
    data.cm = torch.tensor(data.c4_mean, dtype=torch.float32)
    data.cs = torch.tensor(data.c4_std, dtype=torch.float32)
    return data
