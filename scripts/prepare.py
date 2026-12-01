"""Freeze the run-level CV folds: 5 folds x 3 repeats, stratified by label.

    python scripts/prepare.py        # writes results/folds.json

The submitted results/folds.json was produced by this script (seed 0).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_code.data import FOLDS_PATH, load_dataset, make_folds, save_folds  # noqa: E402

if __name__ == "__main__":
    keys, runs, y = load_dataset()
    save_folds(make_folds(keys, y, k=5, repeats=3, seed=0))
    print(f"wrote 15 splits to {FOLDS_PATH}")
