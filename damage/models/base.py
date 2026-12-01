"""Shared model interface.

Every model module in damage/models/ must define:

- `Model`: a subclass of DamageModel.
- `VARIANTS`: {variant_name: config dict}. `Model(**config)` builds that variant.

A Model receives raw inputs (T, 3) float64 and computes any features itself, so
inference code stays model-agnostic.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class DamageModel:
    module_name: str = ""  # set automatically by damage.models.build

    def __init__(self, **config):
        self.config = config

    # --- to implement -----------------------------------------------------
    def fit(self, runs: list[np.ndarray], y: np.ndarray) -> "DamageModel":
        """runs: list of (T_i, 3) float64 inputs; y: (n,) final damage labels."""
        raise NotImplementedError

    def predict_raw(self, x: np.ndarray) -> np.ndarray:
        """(T, 3) -> (T,) unclipped, non-decreasing damage curve. Must be causal."""
        raise NotImplementedError

    def get_state(self) -> dict[str, np.ndarray]:
        """Fitted parameters as numpy arrays (enough to rebuild predictions)."""
        raise NotImplementedError

    def set_state(self, state: dict[str, np.ndarray]) -> None:
        raise NotImplementedError

    # --- provided ---------------------------------------------------------
    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.clip(self.predict_raw(x), 0.0, 1.0)

    def predict_final(self, x: np.ndarray) -> float:
        """Clipped final damage. Override when a cheaper path exists."""
        return float(self.predict(x)[-1])

    def save(self, path: str | Path) -> None:
        meta = {"module": self.module_name, "config": self.config}
        state = {f"p::{k}": np.asarray(v) for k, v in self.get_state().items()}
        np.savez(path, __meta__=np.array(json.dumps(meta)), **state)


def load_model(path: str | Path) -> DamageModel:
    from damage.models import get_module

    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["__meta__"]))
        state = {k[3:]: f[k] for k in f.files if k.startswith("p::")}
    mod = get_module(meta["module"])
    m = mod.Model(**meta["config"])
    m.module_name = meta["module"]
    m.set_state(state)
    return m
