"""Damage model: accumulated exposure through a learned monotone link.

    damage(t) = g( E(t) ),   E(t) = sum_{s<=t} r(x_s),   r = G(f1, f2) * u(f0)

- G and u are small tanh MLPs giving log G and log u on a fine grid (40 bins per
  input), regularized by weight decay. Both are positive, so the rate is too.
- g is piecewise-linear with positive slopes and g(0) = 0, lightly pulled toward
  the identity. Damage therefore starts at 0 and never decreases.

G and u together form a piecewise-constant rate table R over (f1, f2, f0) cells.
Each run's final exposure is sum_cells count * R, where count is the time the run
spent in each cell. Training uses only these per-run counts. Prediction looks up R
at each second's cell and accumulates it, so the fitted objective and the
predictions come from the same model. Inputs are used as given.

Training: squared error on final damage only, one equally weighted term per run.
Runs labelled >= SAT are saturated and penalize under-prediction only. Fitting
uses L-BFGS-B. The weight-decay strength (lambda) is chosen by an inner 4-fold CV
on the training runs only. The final model averages `seeds` fits.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize
from torch import nn

from damage.models.base import DamageModel

SAT = 0.999  # labels at or above this are treated as saturated (damage = 1)
KNOTS = (0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.2, 1.6)  # link g knots in exposure units
RATE_UNIT = 1e4  # rates are in damage per 1e4 s; counts in units of 1e4 s
LO = np.array([0.0, 0.45, 0.45])
HI = np.array([1.0, 1.0, 1.0])
_U0 = float(np.log(np.e - 1.0))  # softplus(_U0) = 1: identity link slopes

VARIANTS = {
    "final": dict(n0=40, n12=40, hidden=16, seeds=5, link_reg=1e-3, inner_folds=4,
                  maxiter=2000, seed=0, lambdas=[1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]),
}


def _bin(v, lo, hi, n):
    return np.clip(np.floor((v - lo) / (hi - lo) * n).astype(np.int64), 0, n - 1)


def _centers(lo, hi, n):
    e = np.linspace(lo, hi, n + 1)
    return 0.5 * (e[:-1] + e[1:])


class _Net(nn.Module):
    """Small tanh MLP: d inputs in [-1, 1] -> 1 output (a log-factor)."""

    def __init__(self, d, hidden):
        super().__init__()
        self.l1 = nn.Linear(d, hidden)
        self.l2 = nn.Linear(hidden, 1)
        with torch.no_grad():
            self.l2.weight.mul_(0.1)
            self.l2.bias.zero_()

    def forward(self, z):
        return self.l2(torch.tanh(self.l1(z))).squeeze(-1)

    def decay(self):
        return self.l1.weight.pow(2).sum() + self.l2.weight.pow(2).sum()


class Model(DamageModel):
    def __init__(self, **config):
        super().__init__(**{**VARIANTS["final"], **config})
        self.n0, self.n12 = int(self.config["n0"]), int(self.config["n12"])
        self.knots = torch.tensor(KNOTS, dtype=torch.float64)
        self.R = []       # per seed: (n12, n12, n0) rate table, damage per RATE_UNIT s
        self.link_u = []  # per seed: link slope parameters
        self.lam = None
        self.inner_scores = None

    # --- binning --------------------------------------------------------------
    def _cells(self, x):
        x = np.asarray(x, dtype=np.float64)
        i0 = _bin(x[:, 0], LO[0], HI[0], self.n0)
        i1 = _bin(x[:, 1], LO[1], HI[1], self.n12)
        i2 = _bin(x[:, 2], LO[2], HI[2], self.n12)
        return (i1 * self.n12 + i2) * self.n0 + i0

    def _counts(self, runs):
        size = self.n12 * self.n12 * self.n0
        C = np.stack([np.bincount(self._cells(x), minlength=size) for x in runs])
        return C.reshape(len(runs), self.n12, self.n12, self.n0) / RATE_UNIT

    # --- link -----------------------------------------------------------------
    def _link(self, E, u):
        widths = torch.cat([self.knots[1:] - self.knots[:-1],
                            torch.tensor([float("inf")], dtype=torch.float64)])
        seg = torch.minimum(torch.clamp(E.unsqueeze(-1) - self.knots, min=0.0), widths)
        return (seg * nn.functional.softplus(u)).sum(-1)

    # --- rate table -------------------------------------------------------------
    def _make(self, y, C, seed):
        """Build parameters for one fit. Returns (params, table_fn, penalty_fn)."""
        torch.manual_seed(seed)
        f = torch.float64
        # constant-rate start: median label / median exposure time
        r0 = max(float(np.median(np.minimum(y, 1.0)) / np.median(C.sum((1, 2, 3)))), 1e-6)
        h = int(self.config["hidden"])
        z0 = torch.tensor(2 * (_centers(LO[0], HI[0], self.n0) - LO[0]) / (HI[0] - LO[0]) - 1, dtype=f)
        z12 = torch.tensor(2 * (_centers(LO[1], HI[1], self.n12) - LO[1]) / (HI[1] - LO[1]) - 1, dtype=f)
        zz = torch.stack(torch.meshgrid(z12, z12, indexing="ij"), -1).reshape(-1, 2)
        n0net = _Net(1, h).double()   # log u(f0)
        n12net = _Net(2, h).double()  # log G(f1, f2)
        logc = torch.tensor(np.log(r0), dtype=f, requires_grad=True)
        nets = [n0net, n12net]

        def table():
            b0 = n0net(z0[:, None])
            a = n12net(zz).reshape(self.n12, self.n12)
            lg = (a - a.mean())[:, :, None] + (b0 - b0.mean())[None, None, :]
            return torch.exp(logc + lg)

        def penalty():
            return sum(n.decay() for n in nets)

        params = [p for n in nets for p in n.parameters()] + [logc]
        for p in params:
            p.requires_grad_(True)
        return params, table, penalty

    # --- fitting ----------------------------------------------------------------
    def _fit_one(self, C, y, lam, seed):
        params, table, penalty = self._make(y, C, seed)
        u = torch.full((len(self.knots),), _U0, dtype=torch.float64, requires_grad=True)
        allp = params + [u]
        Ct = torch.as_tensor(C)
        yt = torch.as_tensor(y)
        sat = yt >= SAT
        n = len(y)
        reg = float(self.config["link_reg"])
        sizes = [p.numel() for p in allp]

        def assign(theta):
            i = 0
            with torch.no_grad():
                for p, s in zip(allp, sizes):
                    p.copy_(torch.as_tensor(theta[i:i + s]).reshape(p.shape))
                    i += s

        def f(theta):
            assign(theta)
            for p in allp:
                p.grad = None
            E = torch.einsum("rijk,ijk->r", Ct, table())
            D = self._link(E, u)
            err = torch.where(sat, torch.relu(1.0 - D), D - yt)
            loss = (err ** 2).mean() + lam / n * penalty() + reg * ((u - _U0) ** 2).sum()
            loss.backward()
            g = np.concatenate([p.grad.detach().numpy().ravel() if p.grad is not None
                                else np.zeros(p.numel()) for p in allp])
            return float(loss.detach()), g

        theta0 = np.concatenate([p.detach().numpy().ravel() for p in allp])
        res = minimize(f, theta0, jac=True, method="L-BFGS-B",
                       bounds=[(None, None)] * len(theta0),
                       options={"maxiter": int(self.config["maxiter"]), "ftol": 1e-13, "gtol": 1e-10})
        assign(res.x)
        with torch.no_grad():
            return table().detach().clone(), u.detach().clone()

    def _final(self, C, R, u):
        with torch.no_grad():
            return self._link(torch.einsum("rijk,ijk->r", torch.as_tensor(C), R), u).numpy()

    def _inner_folds(self, y):
        k = int(self.config["inner_folds"])
        rng = np.random.default_rng(int(self.config["seed"]))
        order = np.argsort(y, kind="stable")
        fold_of = np.empty(len(y), dtype=int)
        for s in range(0, len(y), k):
            grp = order[s:s + k]
            fold_of[grp] = rng.permutation(k)[: len(grp)]
        return [fold_of == j for j in range(k)]

    def fit(self, runs, y):
        y = np.asarray(y, dtype=np.float64)
        C = self._counts(runs)
        lams = list(self.config["lambdas"])
        seed0 = int(self.config["seed"])
        if len(lams) > 1:  # choose lambda by inner CV on the training runs
            scores = []
            for lam in lams:
                se = []
                for te in self._inner_folds(y):
                    R, u = self._fit_one(C[~te], y[~te], lam, seed0)
                    p = np.clip(self._final(C[te], R, u), 0.0, 1.0)
                    se.append(np.mean((p - np.minimum(y[te], 1.0)) ** 2))
                scores.append(float(np.mean(se)))
            self.inner_scores = np.array(scores)
            self.lam = float(lams[int(np.argmin(scores))])
        else:
            self.lam, self.inner_scores = float(lams[0]), np.array([np.nan])
        self.R, self.link_u = [], []
        for s in range(int(self.config["seeds"])):
            R, u = self._fit_one(C, y, self.lam, seed0 + 1000 * s)
            self.R.append(R)
            self.link_u.append(u)
        return self

    # --- prediction -------------------------------------------------------------
    def predict_raw(self, x):
        cells = self._cells(x)
        out = []
        with torch.no_grad():
            for R, u in zip(self.R, self.link_u):
                r = R.reshape(-1).numpy()[cells] / RATE_UNIT
                out.append(self._link(torch.as_tensor(np.cumsum(r)), u).numpy())
        return np.mean(out, axis=0)

    def predict_final(self, x):
        cells = self._cells(x)
        vals = []
        with torch.no_grad():
            for R, u in zip(self.R, self.link_u):
                E = float(np.sum(R.reshape(-1).numpy()[cells])) / RATE_UNIT
                vals.append(float(self._link(torch.tensor([E], dtype=torch.float64), u)[0]))
        return float(np.clip(np.mean(vals), 0.0, 1.0))

    # --- state ------------------------------------------------------------------
    def get_state(self):
        st = {"lam": np.array(self.lam), "inner_scores": np.asarray(self.inner_scores),
              "n_seeds": np.array(len(self.R))}
        for i, (R, u) in enumerate(zip(self.R, self.link_u)):
            st[f"R{i}"] = R.numpy()
            st[f"u{i}"] = u.numpy()
        return st

    def set_state(self, state):
        self.lam = float(state["lam"])
        self.inner_scores = np.asarray(state["inner_scores"])
        n = int(state["n_seeds"])
        self.R = [torch.as_tensor(np.asarray(state[f"R{i}"], dtype=np.float64)) for i in range(n)]
        self.link_u = [torch.as_tensor(np.asarray(state[f"u{i}"], dtype=np.float64)) for i in range(n)]
