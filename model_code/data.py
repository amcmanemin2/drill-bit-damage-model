"""Loading runs and labels, and building run-level CV folds."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FOLDS_PATH = RESULTS_DIR / "folds.json"


def load_runs(path: str | Path = DATA_DIR / "inputs.npz") -> dict[str, np.ndarray]:
    """Return {run_id: (T, 3) float64 array}, keys sorted."""
    with np.load(path) as d:
        return {k: d[k].astype(np.float64) for k in sorted(d.files)}


def load_labels(path: str | Path = DATA_DIR / "final_damage.json") -> dict[str, float]:
    with open(path) as f:
        return {k: float(v) for k, v in sorted(json.load(f).items())}


def load_dataset():
    """Return (keys, runs list, y array) aligned in sorted key order."""
    runs = load_runs()
    labels = load_labels()
    keys = sorted(runs)
    assert set(keys) == set(labels)
    return keys, [runs[k] for k in keys], np.array([labels[k] for k in keys])


def make_folds(keys, y, k: int = 5, repeats: int = 3, seed: int = 0) -> list[dict]:
    """Repeated K-fold over whole runs, stratified by sorted label.

    Runs are sorted by label and cut into consecutive groups of k; within each
    group the runs are randomly spread over the k folds, so every fold sees the
    full damage range. Returns a list of {"repeat", "fold", "train", "test"}.
    """
    keys = list(keys)
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    order = np.argsort(y, kind="stable")
    splits = []
    for r in range(repeats):
        fold_of = np.empty(len(keys), dtype=int)
        for start in range(0, len(keys), k):
            group = order[start:start + k]
            fold_of[group] = rng.permutation(k)[: len(group)]
        for f in range(k):
            test = [keys[i] for i in range(len(keys)) if fold_of[i] == f]
            train = [keys[i] for i in range(len(keys)) if fold_of[i] != f]
            splits.append({"repeat": r, "fold": f, "train": train, "test": test})
    return splits


def save_folds(splits, path: Path = FOLDS_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(splits, f, indent=1)


def load_folds(path: Path = FOLDS_PATH) -> list[dict]:
    with open(path) as f:
        return json.load(f)
