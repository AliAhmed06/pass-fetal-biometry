import math

import numpy as np

from pass_conformal import (DEFAULT_GRID, Stream, envelope_threshold, fdp_curve,
                            min_streams, pass_threshold, stream_tau)


def brute_fdp(score, err, t):
    a = score >= t
    return err[a].mean() if a.any() else 0.0


def test_fdp_curve_matches_bruteforce():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = rng.integers(0, 60)
        s = rng.random(n).round(3)
        e = rng.integers(0, 2, n)
        f = fdp_curve(s, e)
        for i in rng.integers(0, len(DEFAULT_GRID), 30):
            assert abs(f[i] - brute_fdp(s, e, DEFAULT_GRID[i])) < 1e-12


def test_envelope_property():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = rng.integers(1, 80)
        s = rng.random(n)
        e = (rng.random(n) < rng.random()).astype(int)
        q = rng.uniform(0.01, 0.5)
        f = fdp_curve(s, e)
        tau = envelope_threshold(f, q)
        above = DEFAULT_GRID >= tau
        assert (f[above] <= q).all()
        i = np.searchsorted(DEFAULT_GRID, tau)
        if i > 0:
            assert (f[i - 1:] > q).any()


def test_min_streams():
    for d in [0.05, 0.1, 0.2]:
        n = min_streams(d)
        assert math.ceil((1 - d) * (n + 1)) <= n
        assert math.ceil((1 - d) * n) > n - 1
    assert min_streams(0.1) == 9


def test_theorem1_exchangeable_streams():
    rng = np.random.default_rng(2)
    q, delta, n = 0.1, 0.1, 19
    viol = 0
    R = 3000
    for _ in range(R):
        streams = []
        for _k in range(n + 1):
            L = rng.integers(30, 120)
            hard = rng.normal(0, 1.0)
            e = (rng.random(L) < 0.9).astype(int)
            s = 1 / (1 + np.exp(-(np.where(e == 0, 2.0, -1.0 + hard) + rng.normal(0, 1, L))))
            streams.append(Stream(s, np.zeros(L, int), e))
        t = pass_threshold(streams[:n], q, delta)
        test = streams[n]
        viol += brute_fdp(test.score, test.err, t) > q
    rate = viol / R
    se = math.sqrt(delta * (1 - delta) / R)
    assert rate <= delta + 3 * se, rate


def test_worst_class_dominates():
    rng = np.random.default_rng(3)
    for _ in range(50):
        L = 100
        st = Stream(rng.random(L), rng.integers(0, 4, L), rng.integers(0, 2, L))
        assert stream_tau(st, 0.2, worst_class=True) >= stream_tau(st, 0.2) - 1e-12
        t = stream_tau(st, 0.2, worst_class=True)
        for c in range(4):
            m = st.pred == c
            assert brute_fdp(st.score[m], st.err[m], t) <= 0.2 + 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
