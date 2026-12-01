# Drill bit damage estimation

This model predicts a bit's damage at every second of a run from the three input features. It is strictly causal: the prediction at step t uses only inputs at steps ≤ t, and never the run length.

## Repository layout

- **`model_code/`:** the model (`product.py`), loading and saving, data loading, CV and metrics.
- **`trained_model/`:** the saved parameters (`final.npz`) and a record of the final fit (`final_fit.json`).
- **`results/`:** the frozen CV folds and this model's held-out CV predictions.
- **`scripts/`:** make the folds, run CV and train the final model.
- **`predict.py`:** inference.

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv env
env/bin/pip install -r requirements.txt
```

## Inference

```bash
env/bin/python predict.py INPUT.npz OUTPUT.npz          # uses trained_model/final.npz
```

- **`INPUT.npz`:** one `(T, 3)` array per run, in the same format and feature order as the provided `inputs.npz`.
- **`OUTPUT.npz`:** one `(T,)` float64 array per run, under the same keys. Values are damage in [0, 1] and never decrease.
- **Speed:** about 1 s for all 87 training runs on a laptop CPU.

From Python:

```python
from model_code.base import load_model
model = load_model("trained_model/final.npz")
curve = model.predict(x)        # x: (T, 3) array -> (T,) damage curve
```

## Model

    damage(t) = g( E(t) ),   E(t) = Σ_{s ≤ t} G(f1_s, f2_s) · u(f0_s)

- **The rate G · u is positive.** G and u are small tanh networks that give log G and log u on a 40-bin grid per feature.
- **The link g is monotone and piecewise-linear,** with g(0) = 0. So damage starts at 0 and never decreases.
- **Training:**
  - **Loss:** squared error on final damage, with one equally weighted term per run. Runs labelled ≥ 0.999 are treated as saturated and penalize under-prediction only.
  - **Fitting:** L-BFGS. The weight-decay strength is chosen by a 4-fold CV inside the training runs.
  - **Final model:** an average of 5 seeds, fitted on all 87 runs.
- **Prediction:** look up each second's rate, take a running sum, apply g and clip to [0, 1].

The code is in `model_code/product.py`.

## Results

These come from run-level 5-fold CV repeated 3 times: whole runs are held out, never parts of a run. Folds are stratified by label and frozen in `results/folds.json`. The metrics are on held-out runs. Per-step MSE cannot be computed, because only final damage is labelled.

| Metric | Mean ± sd over 3 repeats |
|---|---|
| CV final-damage MSE | 0.00132 ± 0.00011 |
| CV final-damage MAE | 0.0159 ± 0.0018 |
| In-sample final MSE (all 87 runs) | 2.2e-5 |

Per-run held-out predictions are in `results/product/real_final.json`. The final fit's λ, inner-CV scores and in-sample predictions are in `trained_model/final_fit.json`.

## Reproducing

Place the provided `inputs.npz` and `final_damage.json` in `data/`. Then:

```bash
env/bin/python scripts/prepare.py              # CV folds -> results/folds.json (already included)
env/bin/python scripts/cv.py --jobs 5          # CV -> results/product/real_final.json (~10 min)
env/bin/python scripts/train_final.py          # fit on all runs -> trained_model/final.npz (~2 min)
```
