"""Run-level CV of the model: final-damage MSE and MAE on held-out runs.

    python scripts/cv.py [--jobs 5] [--repeats N]

Uses the frozen folds in results/folds.json (5 folds x 3 repeats) and writes
results/product/real_final.json.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_code.cv import run_cv, write_json  # noqa: E402
from model_code.data import RESULTS_DIR, load_folds, load_labels, load_runs  # noqa: E402
from model_code import set_threads  # noqa: E402

MODEL, VARIANT = "product", "final"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=None, help="use only the first N repeats")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=str(RESULTS_DIR / MODEL / f"real_{VARIANT}.json"))
    args = ap.parse_args()

    set_threads()
    runs, labels = load_runs(), load_labels()
    splits = load_folds()
    if args.repeats is not None:
        splits = [s for s in splits if s["repeat"] < args.repeats]
    summary = run_cv(MODEL, VARIANT, splits, runs, labels, jobs=args.jobs)
    write_json(summary, Path(args.out))
    print(f"CV final MSE {summary['final_mse']['mean']:.5f} ± {summary['final_mse']['std']:.5f} "
          f"| MAE {summary['final_mae']['mean']:.4f} | train MSE {summary['train_final_mse']['mean']:.5f} "
          f"| fit {summary['fit_seconds_mean']:.1f}s per split", flush=True)


if __name__ == "__main__":
    main()
