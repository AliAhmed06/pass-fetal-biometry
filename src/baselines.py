from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom

from pass_conformal import DEFAULT_GRID, envelope_threshold, fa_curve, fdp_curve


def loss_curve(st, loss, grid=DEFAULT_GRID):
    if loss == "fdp":
        return fdp_curve(st.score, st.err, grid)
    fa = fa_curve(st.score, st.err, grid).astype(float)
    return fa if loss == "fa" else 1000.0 * fa / max(len(st.score), 1)


def env_tau(st, loss, lam, grid=DEFAULT_GRID):
    return envelope_threshold(loss_curve(st, loss, grid), lam, grid)


def raw_tau(st, loss, lam, grid=DEFAULT_GRID):
    ok = np.where(loss_curve(st, loss, grid) <= lam)[0]
    return float(grid[ok[0]])


def _rank(taus, k):
    taus = np.sort(taus)
    if k <= 0:
        return float(grid_min())
    return float("inf") if k > len(taus) else float(taus[k - 1])


def grid_min():
    return DEFAULT_GRID[0]


def pass_randomized(cal, loss, lam, delta, rng, grid=DEFAULT_GRID):
    n = len(cal)
    taus = [env_tau(s, loss, lam, grid) for s in cal]
    m = math.floor(delta * (n + 1) + 1e-12)
    r = n + 1 - m
    p = delta * (n + 1) - m
    k = r - 1 if rng.random() < p else r
    return _rank(taus, k)


def raw_split_conformal(cal, loss, lam, delta, grid=DEFAULT_GRID):
    n = len(cal)
    r = math.ceil((1 - delta) * (n + 1))
    return _rank([raw_tau(s, loss, lam, grid) for s in cal], r)


def crc_stream(cal, loss, lam, delta=None, grid=DEFAULT_GRID, B=1.0):
    curves = []
    for s in cal:
        c = loss_curve(s, loss, grid)
        curves.append(np.maximum.accumulate(c[::-1])[::-1])
    mean = (np.sum(curves, axis=0) + B) / (len(cal) + 1)
    ok = np.where(mean <= lam)[0]
    return float(grid[ok[0]])


def ltt_stream(cal, loss, lam, delta, eps=0.1, grid=DEFAULT_GRID):
    n = len(cal)
    V = np.zeros(len(grid))
    for s in cal:
        V += loss_curve(s, loss, grid) > lam
    t_hat = float("inf")
    for i in range(len(grid) - 1, -1, -1):
        if binom.cdf(V[i], n, delta) <= eps:
            t_hat = float(grid[i])
        else:
            break
    return t_hat


def stream_outcome(st, t, loss, lam, grid=DEFAULT_GRID):
    curve = loss_curve(st, loss, grid)
    i = np.searchsorted(grid, t)
    i = min(i, len(grid) - 1)
    acc = st.score >= t
    return (curve[i] > lam, (curve[i:] > lam).any(), bool(((st.err == 0) & acc).any()), int(acc.sum()))
