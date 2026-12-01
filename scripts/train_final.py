"""Fit the submitted model on all 87 runs and save it.

    python scripts/train_final.py

Writes trained_model/final.npz and trained_model/final_fit.json (chosen lambda, inner-CV
scores, in-sample final-damage metrics).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from model_code.data import load_dataset  # noqa: E402
from model_code.metrics import final_mae, final_mse  # noqa: E402
from model_code import build, set_threads  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="product")
    ap.add_argument("--variant", default="final")
    ap.add_argument("--out", default=str(ROOT / "trained_model" / "final.npz"))
    args = ap.parse_args()

    set_threads()
    keys, runs, y = load_dataset()
    model = build(args.model, args.variant)
    t0 = time.time()
    model.fit(runs, y)
    fit_s = time.time() - t0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)

    pred = np.array([model.predict_final(x) for x in runs])
    st = model.get_state()
    info = {
        "model": args.model,
        "variant": args.variant,
        "n_runs": len(runs),
        "fit_seconds": round(fit_s, 1),
        "lambda": float(st["lam"]) if "lam" in st else None,
        "inner_scores": np.asarray(st.get("inner_scores", [])).tolist(),
        "train_final_mse": final_mse(pred, y),
        "train_final_mae": final_mae(pred, y),
        "train_pred": dict(zip(keys, pred.round(5).tolist())),
    }
    (out.with_name(out.stem + "_fit.json")).write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "train_pred"}, indent=1))


if __name__ == "__main__":
    main()
