"""Run-level cross-validation: whole runs are held out, never parts of a run.

The model is fit on the frozen train runs of each split (results/folds.json) and
scored on that split's held-out runs. Metrics: model_code.metrics.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from model_code import metrics
from model_code import build, set_threads

_W = {}  # per-process data for workers


def _init_worker(runs, labels):
    set_threads()
    _W.update(runs=runs, labels=labels)


def _fit_split(args):
    model_name, variant, split = args
    runs, labels = _W["runs"], _W["labels"]
    t0 = time.time()
    m = build(model_name, variant)
    m.fit([runs[k] for k in split["train"]], np.array([labels[k] for k in split["train"]]))
    return {"repeat": split["repeat"], "fold": split["fold"], "fit_seconds": time.time() - t0,
            "test_final": {k: m.predict_final(runs[k]) for k in split["test"]},
            "train_final": {k: m.predict_final(runs[k]) for k in split["train"]}}


def run_cv(model_name, variant, splits, runs, labels, jobs=1):
    """Returns a summary dict: per-repeat and mean ± sd held-out final MSE and MAE."""
    tasks = [(model_name, variant, s) for s in splits]
    if jobs > 1:
        with ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(runs, labels)) as ex:
            results = list(ex.map(_fit_split, tasks))
    else:
        _init_worker(runs, labels)
        results = [_fit_split(t) for t in tasks]

    keys = sorted(labels)
    repeats = sorted({r["repeat"] for r in results})
    per_rep = {"final_mse": [], "final_mae": [], "train_final_mse": []}
    per_run_pred = {k: [] for k in keys}
    for rep in repeats:
        rs = [r for r in results if r["repeat"] == rep]
        pred = {k: v for r in rs for k, v in r["test_final"].items()}
        assert sorted(pred) == keys, "each run must be held out exactly once per repeat"
        yt = np.array([labels[k] for k in keys])
        p = np.array([pred[k] for k in keys])
        per_rep["final_mse"].append(metrics.final_mse(p, yt))
        per_rep["final_mae"].append(metrics.final_mae(p, yt))
        tr = [np.mean([(min(max(v, 0), 1) - labels[k]) ** 2 for k, v in r["train_final"].items()])
              for r in rs]
        per_rep["train_final_mse"].append(float(np.mean(tr)))
        for k in keys:
            per_run_pred[k].append(pred[k])

    summary = {"model": model_name, "variant": variant, "n_splits": len(splits), "repeats": repeats,
               "fit_seconds_mean": float(np.mean([r["fit_seconds"] for r in results])),
               "per_run_test_final": per_run_pred}
    for name, vals in per_rep.items():
        summary[name] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "per_repeat": vals}
    return summary


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
