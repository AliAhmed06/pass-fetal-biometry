from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from pass_conformal import (Stream, cfbh_select, evaluate, mondrian_pass,
                            naive_threshold, pass_threshold, pooled_far_threshold,
                            pooled_threshold, stream_descriptor)

C = 4

SCENARIOS = {
    "S1 homogeneous": dict(sd_b=0.0, sd_h=0.0, p_hard=0.0, prev_spread=False),
    "S2 heterogeneous": dict(sd_b=0.7, sd_h=1.0, p_hard=0.0, prev_spread=False),
    "S3 look-alike streams": dict(sd_b=0.7, sd_h=0.5, p_hard=0.15, prev_spread=False),
    "S4 prevalence shift": dict(sd_b=0.7, sd_h=0.7, p_hard=0.05, prev_spread=True),
}


def ar1(rng, L, rho=0.9, sd=1.0):
    e = rng.normal(0, sd * np.sqrt(1 - rho ** 2), L)
    x = np.empty(L)
    x[0] = rng.normal(0, sd)
    for i in range(1, L):
        x[i] = rho * x[i - 1] + e[i]
    return x


def make_stream(rng, sd_b, sd_h, p_hard, prev_spread, sid=""):
    L = int(rng.integers(300, 900))
    true = np.full(L, -1)
    n_seg = rng.poisson(0.5 if (prev_spread and rng.random() < 0.5) else 3) + 1
    for _ in range(n_seg):
        ln = int(rng.integers(5, 25))
        st = int(rng.integers(0, L - ln))
        true[st:st + ln] = rng.integers(0, C)
    b = rng.normal(0, sd_b)
    h = rng.normal(0, sd_h) + (3.0 if rng.random() < p_hard else 0.0)
    noise = ar1(rng, L)
    pos = true >= 0
    logit = np.where(pos, 2.5 + b, -2.5 + h) + noise
    score = 1 / (1 + np.exp(-logit))
    pred = np.where(pos, true, rng.integers(0, C, L))
    wrong = pos & (rng.random(L) < 0.08)
    pred[wrong] = (true[wrong] + rng.integers(1, C, wrong.sum())) % C
    err = ((~pos) | (pred != true)).astype(int)
    return Stream(score, pred, err, sid)


def run_one(scen, kw, n_cal, rng, n_test=200, delta=0.1, lam=2.0, q=0.1):
    extra = [make_stream(rng, **kw) for _ in range(100)]
    edges = np.quantile([stream_descriptor(s) for s in extra], [1 / 3, 2 / 3])
    cal = [make_stream(rng, **kw) for _ in range(n_cal)]
    test = [make_stream(rng, **kw) for _ in range(n_test)]
    rows = []

    def add(target, method, thresholds=None, masks=None, loss="far", level=lam):
        if masks is None:
            if np.isscalar(thresholds):
                thresholds = [thresholds] * len(test)
            masks = [s.score >= t for s, t in zip(test, thresholds)]
        m = evaluate(test, masks, level, worst_class=(loss == "fdp"), loss=loss)
        rows.append(dict(scenario=scen, n_cal=n_cal, target=target, method=method, **m))

    tA = f"FAR<={lam:g}/1000"
    add(tA, "Softmax > 0.9", naive_threshold(cal, lam, delta))
    add(tA, "Pooled-rate (CRC-style)", pooled_far_threshold(cal, lam, delta))
    add(tA, "PASS", pass_threshold(cal, lam, delta, loss="far"))
    add(tA, "PASS-M (Mondrian)", mondrian_pass(cal, test, lam, delta, edges, loss="far"))

    tB = f"FDP<={q:g}"
    add(tB, "Softmax > 0.9", naive_threshold(cal, q, delta), loss="fdp", level=q)
    add(tB, "Pooled-frame threshold", pooled_threshold(cal, q, delta), loss="fdp", level=q)
    add(tB, "Frame-level cfBH", masks=[cfbh_select(cal, s, q) for s in test], loss="fdp", level=q)
    add(tB, "PASS", pass_threshold(cal, q, delta, loss="fdp"), loss="fdp", level=q)
    add(tB, "PASS-WC", pass_threshold(cal, q, delta, loss="fdp", worst_class=True,
                                      classes=range(C)), loss="fdp", level=q)

    tC = "FA=0"
    add(tC, "PASS", pass_threshold(cal, 0, delta, loss="fa"), loss="fa", level=0)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=int, required=True)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    scen, kw = list(SCENARIOS.items())[a.scenario]
    rng = np.random.default_rng(1000 + a.scenario)
    rows = []
    for n_cal in (20, 50, 100, 200):
        for _ in range(a.reps):
            rows += run_one(scen, kw, n_cal, rng)
        print(scen, n_cal, "done", flush=True)
    pd.DataFrame(rows).to_csv(f"{a.out}/sim_raw_s{a.scenario}.csv", index=False)
