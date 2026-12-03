from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

DEFAULT_GRID = np.concatenate([np.linspace(0.0, 1.0, 1001), [np.inf]])


@dataclass
class Stream:
    score: np.ndarray
    pred: np.ndarray
    err: np.ndarray
    sid: str = ""

    def __post_init__(self):
        self.score = np.asarray(self.score, dtype=float)
        self.pred = np.asarray(self.pred, dtype=int)
        self.err = np.asarray(self.err, dtype=int)
        n = len(self.score)
        if not (len(self.pred) == n and len(self.err) == n):
            raise ValueError("score, pred and err must have equal length")


def fdp_curve(score: np.ndarray, err: np.ndarray, grid: np.ndarray = DEFAULT_GRID) -> np.ndarray:
    order = np.argsort(score)
    s_sorted = score[order]
    e_sorted = err[order]
    idx = np.searchsorted(s_sorted, grid, side="left")
    n = len(score)
    cum_err_from_top = np.concatenate([np.cumsum(e_sorted[::-1])[::-1], [0]])
    accepted = n - idx
    errors = cum_err_from_top[idx]
    return np.where(accepted > 0, errors / np.maximum(accepted, 1), 0.0)


def envelope_threshold(fdp: np.ndarray, q: float, grid: np.ndarray = DEFAULT_GRID) -> float:
    ok = fdp <= q
    if not ok[-1]:
        raise ValueError("grid must end with +inf")
    bad = np.where(~ok)[0]
    if len(bad) == 0:
        return float(grid[0])
    return float(grid[bad[-1] + 1])


def stream_tau(st: Stream, q: float, grid: np.ndarray = DEFAULT_GRID,
               worst_class: bool = False, classes: Iterable[int] | None = None) -> float:
    if not worst_class:
        return envelope_threshold(fdp_curve(st.score, st.err, grid), q, grid)
    cls = sorted(set(classes)) if classes is not None else sorted(set(st.pred.tolist()))
    taus = [grid[0]]
    for c in cls:
        m = st.pred == c
        if m.any():
            taus.append(envelope_threshold(fdp_curve(st.score[m], st.err[m], grid), q, grid))
    return float(max(taus))


def fa_curve(score: np.ndarray, err: np.ndarray, grid: np.ndarray = DEFAULT_GRID) -> np.ndarray:
    e_scores = np.sort(score[err == 1])
    return len(e_scores) - np.searchsorted(e_scores, grid, side="left")


def stream_tau_loss(st: Stream, loss: str, level: float, grid: np.ndarray = DEFAULT_GRID,
                    worst_class: bool = False, classes: Iterable[int] | None = None) -> float:
    def curve(score, err):
        if loss == "fdp":
            return fdp_curve(score, err, grid)
        fa = fa_curve(score, err, grid)
        if loss == "fa":
            return fa.astype(float)
        if loss == "far":
            return 1000.0 * fa / max(len(st.score), 1)
        raise ValueError(loss)

    if not worst_class:
        return envelope_threshold(curve(st.score, st.err), level, grid)
    cls = sorted(set(classes)) if classes is not None else sorted(set(st.pred.tolist()))
    taus = [grid[0]]
    for c in cls:
        m = st.pred == c
        if m.any():
            taus.append(envelope_threshold(curve(st.score[m], st.err[m]), level, grid))
    return float(max(taus))


def conformal_rank_threshold(taus: Sequence[float], delta: float) -> float:
    taus = np.sort(np.asarray(taus, dtype=float))
    n = len(taus)
    r = math.ceil((1 - delta) * (n + 1))
    return float("inf") if r > n else float(taus[r - 1])


def pass_threshold(cal: Sequence[Stream], q: float, delta: float,
                   grid: np.ndarray = DEFAULT_GRID, worst_class: bool = False,
                   classes: Iterable[int] | None = None, loss: str = "fdp") -> float:
    taus = [stream_tau_loss(s, loss, q, grid, worst_class, classes) for s in cal]
    return conformal_rank_threshold(taus, delta)


def stream_descriptor(st: Stream, k: int = 20) -> float:
    s = np.sort(st.score)[::-1]
    return float(s[:k].mean()) if len(s) else 0.0


def mondrian_pass(cal: Sequence[Stream], test: Sequence[Stream], q: float, delta: float,
                  edges: Sequence[float], loss: str = "far", grid: np.ndarray = DEFAULT_GRID,
                  worst_class: bool = False, classes: Iterable[int] | None = None) -> list[float]:
    edges = np.asarray(edges, dtype=float)
    bin_of = lambda st: int(np.searchsorted(edges, stream_descriptor(st), side="right"))
    taus_by_bin: dict[int, list[float]] = {}
    for st in cal:
        taus_by_bin.setdefault(bin_of(st), []).append(
            stream_tau_loss(st, loss, q, grid, worst_class, classes))
    thr = {b: conformal_rank_threshold(t, delta) for b, t in taus_by_bin.items()}
    return [thr.get(bin_of(st), float("inf")) for st in test]


def pooled_far_threshold(cal: Sequence[Stream], lam: float, delta: float,
                         grid: np.ndarray = DEFAULT_GRID, **_) -> float:
    s = np.concatenate([c.score for c in cal])
    e = np.concatenate([c.err for c in cal])
    far = 1000.0 * fa_curve(s, e, grid) / len(s)
    return envelope_threshold(far, lam, grid)


def min_streams(delta: float) -> int:
    n = 1
    while math.ceil((1 - delta) * (n + 1)) > n:
        n += 1
    return n


def naive_threshold(_cal, q, delta, t: float = 0.9, **_) -> float:
    return t


def pooled_threshold(cal: Sequence[Stream], q: float, delta: float,
                     grid: np.ndarray = DEFAULT_GRID, **_) -> float:
    s = np.concatenate([c.score for c in cal])
    e = np.concatenate([c.err for c in cal])
    return envelope_threshold(fdp_curve(s, e, grid), q, grid)


def cfbh_select(cal: Sequence[Stream], test: Stream, q: float) -> np.ndarray:
    s_cal = np.concatenate([c.score for c in cal])
    e_cal = np.concatenate([c.err for c in cal]).astype(bool)
    null_scores = np.sort(s_cal[e_cal])
    N = len(s_cal)
    ge = len(null_scores) - np.searchsorted(null_scores, test.score, side="left")
    p = (1.0 + ge) / (N + 1.0)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    crit = q * np.arange(1, m + 1) / m
    passed = np.where(p[order] <= crit)[0]
    mask = np.zeros(m, dtype=bool)
    if len(passed):
        mask[order[: passed[-1] + 1]] = True
    return mask


def stream_metrics(st: Stream, accept: np.ndarray) -> dict:
    a = accept.sum()
    fd = (st.err[accept] == 1).sum()
    return {
        "accepted": int(a),
        "fdp": float(fd / a) if a else 0.0,
        "fa": int(fd),
        "far": float(1000.0 * fd / max(len(st.score), 1)),
        "hit": int(((st.err == 0) & accept).any()),
    }


def evaluate(test: Sequence[Stream], accept_masks: Sequence[np.ndarray], q: float,
             worst_class: bool = False, loss: str = "fdp") -> dict:
    rows = []
    for st, acc in zip(test, accept_masks):
        m = stream_metrics(st, acc)
        if worst_class:
            worst = 0.0
            for c in np.unique(st.pred[acc]):
                mc = acc & (st.pred == c)
                worst = max(worst, st.err[mc].mean())
            m["fdp_worst_class"] = float(worst)
        rows.append(m)
    fdps = np.array([r["fdp"] for r in rows])
    losses = np.array([r[loss] for r in rows], dtype=float)
    out = {
        "violation_rate": float((losses > q).mean()),
        "mean_fdp": float(fdps.mean()),
        "p95_fdp": float(np.quantile(fdps, 0.95)),
        "yield": float(np.mean([r["hit"] for r in rows])),
        "mean_accepted": float(np.mean([r["accepted"] for r in rows])),
    }
    if worst_class:
        w = np.array([r["fdp_worst_class"] for r in rows])
        out["violation_rate_worst_class"] = float((w > q).mean())
    return out
