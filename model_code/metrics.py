"""Evaluation metrics, as defined in INSTRUCTIONS.txt.

Final-damage MSE and MAE: one value per run, averaged equally across runs. (The
per-step metric needs reference curves, which are not available.)

Predictions are clipped to [0, 1] (allowed by the spec) before scoring.
"""
from __future__ import annotations

import numpy as np


def _clip(p):
    return np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)


def final_mse(pred_final, y_final) -> float:
    return float(np.mean((_clip(pred_final) - np.asarray(y_final, dtype=np.float64)) ** 2))


def final_mae(pred_final, y_final) -> float:
    return float(np.mean(np.abs(_clip(pred_final) - np.asarray(y_final, dtype=np.float64))))
