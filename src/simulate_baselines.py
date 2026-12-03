import argparse
import os

import numpy as np
import pandas as pd

from baselines import (crc_stream, env_tau, ltt_stream, pass_randomized, raw_split_conformal,
                          stream_outcome)
from pass_conformal import pass_threshold
from simulate import SCENARIOS, make_stream


def run(scen_idx, reps, n_cals=(50, 100, 200), n_test=200, delta=0.1):
    scen, kw = list(SCENARIOS.items())[scen_idx]
    rng = np.random.default_rng(2000 + scen_idx)
    rows = []
    for n_cal in n_cals:
        for rep in range(reps):
            cal = [make_stream(rng, **kw) for _ in range(n_cal)]
            test = [make_stream(rng, **kw) for _ in range(n_test)]
            for loss, lam in [("fdp", 0.1), ("far", 2.0)]:
                thr = {
                    "PASS": pass_threshold(cal, lam, delta, loss=loss),
                    "PASS-R": pass_randomized(cal, loss, lam, delta, rng),
                    "Raw split conformal (no envelope)": raw_split_conformal(cal, loss, lam, delta),
                    "LTT (eps=0.1)": ltt_stream(cal, loss, lam, delta),
                }
                if loss == "fdp":
                    thr["CRC on expected stream FDP"] = crc_stream(cal, loss, lam)
                for name, t in list(thr.items()) + [("Oracle (own threshold)", None)]:
                    out = []
                    for s in test:
                        tt = env_tau(s, loss, lam) if t is None else t
                        out.append(stream_outcome(s, tt, loss, lam))
                    o = np.array(out, dtype=float)
                    rows.append(dict(scenario=scen, n_cal=n_cal, rep=rep, target=f"{loss}<={lam:g}",
                                     method=name, viol_at_t=o[:, 0].mean(), viol_simul=o[:, 1].mean(),
                                     yield_=o[:, 2].mean(), accepted=o[:, 3].mean()))
        print(scen, n_cal, "done", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=int, required=True)
    ap.add_argument("--reps", type=int, default=60)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    run(a.scenario, a.reps).to_csv(f"results/sim_baselines_s{a.scenario}.csv", index=False)
