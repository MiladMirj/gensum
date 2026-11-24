# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Tests of the checkpoint rules on fixed cases and, if a reference implementation is given,
# equivalence on random curves to 1e-9.

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rules import PEMA_DECAY, prediction_ema, smooth_curve, val_pema_epoch

TOL = 1e-9
DEFAULT_SF = os.environ.get("SUMFORGE_SRC", "")


def sumforge_case_tests():
    rng = np.random.default_rng(0)
    curve = rng.random(25)
    s = smooth_curve(curve)
    for e in range(len(curve)):
        assert abs(s[e] - prediction_ema(curve[:, None], e)[0]) <= 1e-15
    assert s[0] == curve[0]
    assert val_pema_epoch(np.full(6, 0.5)) == 0
    curve = np.full(20, 0.3)
    curve[2] = 1.0
    curve[8:15] = 0.8
    assert int(np.argmax(curve)) == 2
    assert 8 <= val_pema_epoch(curve) <= 14
    assert val_pema_epoch(np.array([0.1, 0.5, 0.4, np.nan, np.nan])) == 2
    assert val_pema_epoch(np.array([np.nan, np.nan])) is None
    assert PEMA_DECAY == 0.9
    return 7


def load_sumforge(path):
    src = open(path, encoding="utf-8").read()
    ns = {"np": np, "__name__": "sumforge_selection_copy"}
    exec("from __future__ import annotations\nPEMA_DECAY = 0.9\n" + src[src.index("def prediction_ema"):src.index("def canonical_rule_name")], ns)
    assert "PEMA_DECAY = 0.9" in src, "SumForge's decay changed"
    return ns["prediction_ema"], ns["smooth_curve"], ns["val_pema_epoch"]


def equivalence(path, n=2000):
    pe, sc, vp = load_sumforge(path)
    rng = np.random.default_rng(1)
    worst, cases = 0.0, 0
    for i in range(n):
        E, T = int(rng.integers(1, 60)), int(rng.integers(1, 40))
        traj = rng.standard_normal((E, T))
        curve = rng.standard_normal(E)
        if i % 5 == 0:
            a = int(rng.integers(0, E))
            curve[a:] = np.nan
            traj[a:] = np.nan
        for ep in (None, int(rng.integers(0, E))):
            x, y = prediction_ema(traj, ep), pe(traj, ep)
            both = np.isfinite(x) & np.isfinite(y)
            assert np.array_equal(np.isfinite(x), np.isfinite(y))
            worst = max(worst, float(np.max(np.abs(x[both] - y[both]), initial=0.0)))
        x, y = smooth_curve(curve), sc(curve)
        assert np.array_equal(np.isfinite(x), np.isfinite(y))
        worst = max(worst, float(np.max(np.abs(x[np.isfinite(x)] - y[np.isfinite(y)]), initial=0.0)))
        assert val_pema_epoch(curve) == vp(curve)
        cases += 1
    return cases, worst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sumforge", default=DEFAULT_SF)
    a = ap.parse_args()
    print(f"[md] rules: {sumforge_case_tests()} SumForge test assertions pass")
    if os.path.exists(a.sumforge):
        cases, worst = equivalence(a.sumforge)
        ok = worst <= TOL
        print(f"[md] rules vs SumForge ({a.sumforge}): {cases} random cases, max |difference| {worst:.2e}, "
              f"same chosen epoch in every case -> {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    print("[md] rules: no reference implementation given (--sumforge or SUMFORGE_SRC); only the test cases were checked")
