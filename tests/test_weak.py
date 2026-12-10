"""ทดสอบ src/weak.py  รัน: pytest tests/"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import weak  # noqa: E402


def test_rules_basic():
    cases = {
        "ผูกคอตาย": "X70", "จมน้ำ": "W74", "ถูกยิงที่ศีรษะ": "X95", "อุบัติเหตุจราจร": "V89",
        "อุบัติเหตุรถจักรยานยนต์ชนรถยนต์": "V23", "ขับรถจักรยานยนต์ชนท้ายรถบรรทุก": "V24",
        "รถจักรยานยนต์ล้มเอง": "V28", "ตกจากที่สูง": "W17", "กะโหลกศีรษะแตก": "X59",
        "มะเร็งตับระยะสุดท้าย": "C22", "ติดเชื้อโควิด-19": "U07", "ชราภาพ": "R54", "ไม่ทราบสาเหตุ": "R99",
    }
    for text, code in cases.items():
        assert weak.apply_rules(text)[0] == code, text


def test_rules_order_and_exclusions():
    assert weak.apply_rules("มะเร็งปอดและมะเร็งตับ")[0] == "C34"            # ตำแหน่งที่เขียนก่อน
    assert weak.apply_rules("เลือดออกในสมองจากอุบัติเหตุจราจร")[0] == "V89"  # สาเหตุภายนอกมาก่อน
    assert weak.apply_rules("เลือดออกในสมองจากความดันโลหิตสูง")[0] == "I61"
    assert weak.apply_rules("กระดูกพรุน กระดูกขาซ้ายหัก")[0] == ""            # ไม่ใช่การบาดเจ็บจากภายนอก
    assert weak.apply_rules("ปอดติดเชื้อ")[0] == ""                          # ไม่มีกฎ → ให้ retrieval


def test_combine_priority():
    rule = pd.Series(["X70", "", "", ""])
    emb = pd.Series(["", "I50", "", ""])
    ret = pd.Series(["X70", "I50", "J18", "J18"])
    score = pd.Series([0.9, 0.9, 0.9, 0.2])
    out = weak.combine(rule, emb, ret, score, tau=0.5)
    assert out["weak3"].tolist() == ["X70", "I50", "J18", ""]
    assert out["source"].tolist() == ["rule", "embedded", "retrieval", ""]


def test_rules_do_not_confuse_taek_and_lom_leow():
    assert weak.apply_rules("เส้นเลือดในสมองแตก")[0] == "I61"                 # "แตก" ไม่ใช่ "ตก"
    assert weak.apply_rules("อุบัติเหตุจักรยานยนต์กะโหลกศีรษะแตก")[0] == "V29"
    assert weak.apply_rules("กะโหลกแตก ระบบหายใจล้มเหลว")[0] == "X59"           # "ล้มเหลว" ไม่ใช่ "ล้ม"
