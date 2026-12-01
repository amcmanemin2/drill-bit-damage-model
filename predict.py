"""Inference: per-step damage for every run in an NPZ.

    python predict.py INPUT.npz OUTPUT.npz [--model trained_model/final.npz]

INPUT.npz: one (T, 3) array per run (same format and feature order as
data/inputs.npz). OUTPUT.npz: one (T,) float64 array per run with the same keys,
damage in [0, 1]. Each prediction at step t uses only inputs at steps <= t.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from model_code import set_threads  # noqa: E402
from model_code.base import load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--model", default=str(ROOT / "trained_model" / "final.npz"))
    args = ap.parse_args()

    set_threads()
    model = load_model(args.model)
    out = {}
    with np.load(args.input) as d:
        for k in d.files:
            x = np.asarray(d[k], dtype=np.float64)
            if x.ndim != 2 or x.shape[1] != 3:
                raise ValueError(f"{k}: expected (T, 3), got {x.shape}")
            p = model.predict(x)
            assert p.shape == (len(x),)
            out[k] = p
    np.savez(args.output, **out)
    print(f"wrote {len(out)} runs to {args.output}")


if __name__ == "__main__":
    main()
