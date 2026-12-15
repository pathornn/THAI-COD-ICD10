import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate as ev  # noqa: E402


def test_mcnemar_symmetric_and_extreme():
    a = np.array([1, 1, 1, 1, 0, 0], bool)
    b = np.array([0, 0, 0, 0, 0, 0], bool)
    n10, n01, p = ev.mcnemar(a, b)
    assert (n10, n01) == (4, 0) and abs(p - 0.125) < 1e-9
    assert ev.mcnemar(a, a)[2] == 1.0


def test_bootstrap_ci_contains_point():
    x = np.r_[np.ones(70), np.zeros(30)]
    v, lo, hi = ev.bootstrap_ci(lambda i: x[i].mean(), len(x), 300)
    assert lo <= v <= hi and abs(v - 0.7) < 1e-9


def test_paired_bootstrap_detects_difference():
    a = np.r_[np.ones(90), np.zeros(10)]; b = np.r_[np.ones(50), np.zeros(50)]
    d, lo, hi, p = ev.paired_bootstrap(lambda i: a[i].mean(), lambda i: b[i].mean(), 100, 300)
    assert d > 0 and lo > 0 and p < 0.05


def test_threshold_for_precision():
    conf = np.array([.99, .95, .9, .8, .7, .6])
    ok = np.array([1, 1, 1, 0, 1, 0], bool)
    assert ev.threshold_for_precision(conf, ok, 1.0, min_n=1) == .9
    assert ev.threshold_for_precision(conf, ok, 1.0, min_n=4) is None


def test_token_f1():
    assert ev.token_f1(["ปอด", "อักเสบ"], ["ปอด", "อักเสบ"]) == 1.0
    assert ev.token_f1(["ปอด"], ["ตับ"]) == 0.0
    assert abs(ev.token_f1(["ปอด", "อักเสบ", "รุนแรง"], ["ปอด", "อักเสบ"]) - 0.8) < 1e-9
