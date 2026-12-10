"""ทดสอบ src/ngram_lm.py  รัน: pytest tests/"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ngram_lm import CharLM, NgramLM  # noqa: E402

random.seed(0)
WORDS = "เลือด ออก ใน สมอง ติดเชื้อ กระแสเลือด จาก อุบัติเหตุ".split()
SEQS = [[random.choice(WORDS) for _ in range(random.randint(1, 6))] for _ in range(300)]


def test_probabilities_sum_to_one():
    lm = NgramLM(order=3, min_count=1).fit(SEQS)
    vocab = [w for w in lm.itos if w != "<s>"]
    for sm, k in [("kn", 1), ("laplace", 1), ("laplace", 0.01)]:
        lm.set_smoothing(sm, k)
        for n in (1, 2, 3):
            for ctx in ([], ["เลือด"], ["เลือด", "ออก"], ["ไม่มีคำนี้", "ใน"]):
                assert abs(sum(lm.prob(w, ctx, n) for w in vocab) - 1) < 1e-9


def test_mle_unseen_is_infinite_and_kn_is_finite():
    lm = NgramLM(order=2, min_count=1).fit([["ก", "ข"], ["ข", "ค"]])
    lm.set_smoothing("mle")
    assert lm.perplexity([["ค", "ก"]]) == math.inf
    lm.set_smoothing("kn")
    assert lm.perplexity([["ค", "ก"]]) < math.inf


def test_top_next_and_save_load(tmp_path):
    lm = NgramLM(order=3, min_count=1).fit([["เลือด", "ออก", "ใน", "สมอง"]] * 5 + [["เลือด", "ออก", "ใน", "ปอด"]])
    assert lm.top_next(["ออก", "ใน"], k=1)[0][0] == "สมอง"
    lm.save(tmp_path / "lm.pkl")
    lm2 = NgramLM.load(tmp_path / "lm.pkl")
    assert abs(lm2.prob("สมอง", ["ออก", "ใน"]) - lm.prob("สมอง", ["ออก", "ใน"])) < 1e-12


def test_char_lm_prefers_real_word():
    clm = CharLM(order=4).fit_words({w: 1 for w in ["หัวใจ", "หัวเข่า", "ใจสั่น", "ล้มเหลว", "เหลว"]})
    assert clm.word_ppl("หัวใจ") < clm.word_ppl("หังใจ")
