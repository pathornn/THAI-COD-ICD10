"""ทดสอบ src/retrieval.py และ build_icd_dict.apply_fixes  รัน: pytest tests/"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import retrieval as R  # noqa: E402
from build_icd_dict import apply_fixes  # noqa: E402


def test_apply_fixes_is_idempotent_and_fills_covid():
    d = pd.DataFrame({"code": ["U071", "I499", "W019"], "code3": ["U07", "I49", "W01"],
                      "name_th": ["", "หัวใจเต้นผิด่จังหวะ", "การล้อมบนพื้นระดับเดียวกัน"], "code3_th": ["", "", ""]})
    a = apply_fixes(d)
    assert "โควิด" in a.loc[0, "name_th"] and a.loc[1, "name_th"] == "หัวใจเต้นผิดจังหวะ"
    assert a.loc[2, "name_th"].startswith("การล้มบนพื้น")
    assert apply_fixes(a).equals(a)


def test_to_code3_dedup_and_injury_map():
    res = [[("S0220", .9), ("S021", .8), ("V892", .7), ("I619", .6)]]
    assert R.to_code3(res) == [["S02", "V89", "I61"]]
    assert R.to_code3(res, map_injury=True) == [["X59", "V89", "I61"]]


def test_metrics():
    gold, ranked = ["A41", "J18"], [["A41", "J18"], ["I50", "J18"]]
    assert R.recall_at_k(gold, ranked, 1) == 0.5 and R.recall_at_k(gold, ranked, 2) == 1.0
    assert abs(R.mrr(gold, ranked) - 0.75) < 1e-9


def test_organ_penalty_prefers_matching_organ():
    docs = pd.Series({"C340": "เนื้องอกร้ายของปอด", "C069": "เนื้องอกร้ายของปาก"})
    res = [[("C069", 0.9), ("C340", 0.8)]]
    out = R.organ_penalty(["เนื้องอกร้ายของปอด"], res, docs, 0.5)
    assert out[0][0][0] == "C340"


def test_tfidf_retriever_and_coding_rules():
    docs = pd.Series({"W749": "จมน้ำ", "J189": "ปอดบวม", "P220": "ภาวะหายใจลำบากของทารกแรกเกิด"})
    tf = R.TfidfRetriever().fit(docs)
    assert tf.search(["จมน้ำตาย"], 1)[0][0][0] == "W749"
    ranked = R.coding_rules(["หายใจลำบาก"], [[("P220", 1.0), ("J189", 0.8)]], poq_penalty=0.5)
    assert ranked[0][0][0] == "J189"


def test_external_cause_regex_ignores_taek_and_failure():
    assert not R.EXTERNAL.search("ระบบหายใจล้มเหลว")
    assert not R.EXTERNAL.search("เส้นเลือดในสมองแตก")
    assert R.EXTERNAL.search("ตกจากที่สูง") and R.EXTERNAL.search("หกล้ม")
