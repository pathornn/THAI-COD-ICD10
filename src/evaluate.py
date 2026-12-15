"""evaluate: ตัวชี้วัดพร้อมช่วงความเชื่อมั่น และการทดสอบความต่างระหว่างโมเดล (README หัวข้อ 7.2)

- bootstrap_ci        : 95% CI ของตัวชี้วัดใดก็ได้ (สุ่มข้อความแบบใส่คืน 1,000 รอบ)
- paired_bootstrap    : ความต่างของตัวชี้วัดระหว่าง 2 โมเดลบนข้อความชุดเดียวกัน + p-value สองทาง
- mcnemar             : exact McNemar test บนผลถูก/ผิดรายข้อความ
- coverage_precision  : เส้น coverage–precision สำหรับ selective prediction (RQ6)
"""

from __future__ import annotations

from math import comb
from typing import Callable

import numpy as np
from sklearn.metrics import f1_score


def macro_f1(y_true, y_pred, labels=None) -> float:
    return f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)


def bootstrap_ci(metric: Callable[[np.ndarray], float], n: int, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05):
    """metric(idx) คืนค่าตัวชี้วัดบนข้อความ idx · คืน (ค่าจริง, ล่าง, บน)"""
    rng = np.random.default_rng(seed)
    point = metric(np.arange(n))
    vals = np.array([metric(rng.integers(0, n, n)) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def paired_bootstrap(metric_a: Callable[[np.ndarray], float], metric_b: Callable[[np.ndarray], float], n: int,
                     n_boot: int = 1000, seed: int = 42):
    """ความต่าง a − b พร้อม 95% CI และ p-value สองทาง (สัดส่วนรอบที่ความต่างกลับเครื่องหมาย × 2)"""
    rng = np.random.default_rng(seed)
    idx0 = np.arange(n)
    diff = metric_a(idx0) - metric_b(idx0)
    d = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d.append(metric_a(idx) - metric_b(idx))
    d = np.array(d)
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(diff), float(lo), float(hi), float(min(p, 1.0))


def mcnemar(correct_a, correct_b) -> tuple[int, int, float]:
    """exact McNemar: b = a ถูก/b ผิด, c = a ผิด/b ถูก · คืน (b, c, p สองทาง)"""
    a, b_ = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    b, c = int(np.sum(a & ~b_)), int(np.sum(~a & b_))
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, float(min(p, 1.0))


def coverage_precision(conf, correct) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """เรียงตามความมั่นใจจากมากไปน้อย · คืน (threshold, coverage, precision) ที่แต่ละจุดตัด"""
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    order = np.argsort(-conf, kind="stable")
    c, ok = conf[order], correct[order]
    k = np.arange(1, len(c) + 1)
    return c, k / len(c), np.cumsum(ok) / k


def threshold_for_precision(conf, correct, target: float = 0.95, min_n: int = 20) -> float | None:
    """threshold ต่ำสุดที่ precision ของส่วนที่ conf ≥ threshold ยัง ≥ target (ต้องมีอย่างน้อย min_n ข้อความ)
    คืน None ถ้าไม่มีจุดไหนถึง"""
    thr, cov, prec = coverage_precision(conf, correct)
    ok = [(t, i) for i, t in enumerate(thr) if i + 1 >= min_n and prec[i] >= target
          and (i + 1 == len(thr) or thr[i + 1] < t)]           # ตัดที่ขอบของค่าที่เท่ากันเท่านั้น
    return float(min(t for t, _ in ok)) if ok else None


def token_f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    """F1 ระดับโทเคนแบบ SQuAD (นับซ้ำได้)"""
    from collections import Counter
    if not pred_tokens and not gold_tokens:
        return 1.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    p, r = same / len(pred_tokens), same / len(gold_tokens)
    return 2 * p * r / (p + r)
