# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Checkpoint rules: prediction EMA over the saved epochs (main rule) and smoothed validation
# selection (second rule).

from __future__ import annotations

import numpy as np

PEMA_DECAY = 0.9


def prediction_ema(traj: np.ndarray, epoch: int | None = None, decay: float = PEMA_DECAY):
    traj = np.asarray(traj, dtype=np.float64)
    last = traj.shape[0] - 1 if epoch is None else min(int(epoch), traj.shape[0] - 1)
    w = decay ** np.arange(last, -1, -1.0)
    return (w[:, None] * traj[: last + 1]).sum(axis=0) / w.sum()


def smooth_curve(curve: np.ndarray, decay: float = PEMA_DECAY) -> np.ndarray:
    c = np.asarray(curve, dtype=np.float64)
    out = np.empty_like(c)
    num = den = 0.0
    for e, x in enumerate(c):
        num = decay * num + x
        den = decay * den + 1.0
        out[e] = num / den
    return out


def val_pema_epoch(val_curve: np.ndarray, decay: float = PEMA_DECAY) -> int | None:
    s = smooth_curve(val_curve, decay)
    finite = np.isfinite(s)
    if not finite.any():
        return None
    return int(np.argmax(np.where(finite, s, -np.inf)))
