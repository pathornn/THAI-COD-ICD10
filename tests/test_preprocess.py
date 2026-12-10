"""ทดสอบ src/preprocess.py  รัน: pytest tests/"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocess import (clean_text, normalize_medical, preprocess,  # noqa: E402
                        split_causes, strip_hedge, strip_reported, tokenize)


def test_clean_quotes_and_dashes():
    assert clean_text('" จมน้ำ "') == "จมน้ำ"
    assert clean_text("- ตับแตกจากอุบัติเหตุจราจร -") == "ตับแตกจากอุบัติเหตุจราจร"


def test_clean_double_sara_e():
    assert clean_text("เเผลกดทับ") == "แผลกดทับ"


def test_spelling():
    assert normalize_medical("เสียเลือดที่ศรีษะ") == "เสียเลือดที่ศีรษะ"
    assert normalize_medical("ช๊อคจากเสียเลือด") == "ช็อกจากเสียเลือด"
    assert normalize_medical("เกลือแร่เสียสมดุลย์") == "เกลือแร่เสียสมดุล"


def test_spelling_does_not_touch_correct_words():
    assert normalize_medical("อุบัติเหตุจราจร") == "อุบัติเหตุจราจร"
    assert normalize_medical("ผูกคอด้วยเชือก") == "ผูกคอด้วยเชือก"
    assert normalize_medical("มะเร็งปอด") == "มะเร็งปอด"


def test_abbrev():
    assert "รถจักรยานยนต์" in normalize_medical("อุบัติเหตุ รจย เฉี่ยวชน")
    assert normalize_medical("CA ปอด") == "มะเร็ง ปอด"
    assert "เอชไอวี" in normalize_medical("ติดเชื้อ HIV")


def test_english_lowercase():
    assert normalize_medical("Pneumonia") == "pneumonia"


def test_hedge():
    text, hedged = strip_hedge("สันนิษฐานว่าหัวใจล้มเหลว")
    assert hedged and text == "หัวใจล้มเหลว"
    assert strip_hedge("หัวใจล้มเหลว") == ("หัวใจล้มเหลว", False)


def test_split_jaak():
    segs = split_causes("ภาวะหัวใจวายจากไตวาย")
    assert [(s["text"], s["role"]) for s in segs] == [("ภาวะหัวใจวาย", "immediate"), ("ไตวาย", "underlying")]


def test_split_chain_three():
    segs = split_causes("ติดเชื้อในกระแสเลือดจากแผลกดทับจากอัมพาต")
    assert [s["role"] for s in segs] == ["immediate", "intermediate", "underlying"]


def test_split_forward_connector():
    segs = split_causes("เบาหวานทำให้ไตวาย")
    assert {s["text"]: s["role"] for s in segs} == {"ไตวาย": "immediate", "เบาหวาน": "underlying"}


def test_split_list():
    segs = split_causes("ปอดอักเสบ, ไตวาย")
    assert [s["role"] for s in segs] == ["listed", "listed"]


def test_preprocess_end_to_end():
    r = preprocess("สันนิษฐานว่าเสียชีวิตจากปอดติดเชื้อรุนแรง")
    assert r["is_hedged"] and r["text"] == "ปอดติดเชื้อรุนแรง"
    r = preprocess("ช๊อคจาก CA ปอด")
    assert r["underlying"] == "มะเร็ง ปอด" and r["has_mechanism"]


def test_tokenize_keeps_medical_terms():
    assert "ติดเชื้อ" in tokenize("ปอดติดเชื้อในกระแสเลือด") or "ปอดติดเชื้อ" in tokenize("ปอดติดเชื้อในกระแสเลือด")
    assert "ช็อก" in tokenize("ช็อกจากเสียเลือด")
    assert "รถจักรยานยนต์" in tokenize("อุบัติเหตุรถจักรยานยนต์")


def test_stopwords_keep_causal_words():
    toks = tokenize("หัวใจวายจากไตวาย", remove_stop=True)
    assert "จาก" in toks


def test_brackets_keep_content():
    assert clean_text("ฆ่าตัวตาย( กินยาฆ่าแมลง)") == "ฆ่าตัวตาย กินยาฆ่าแมลง"
    assert clean_text("กินสารพิษ (ด่าง)") == "กินสารพิษ ด่าง"


def test_reported_phrase():
    text, rep = strip_reported("ได้รับแจ้งจากผู้แจ้งว่า ไตวายจากความดันโลหิตสูง")
    assert rep and text == "ไตวายจากความดันโลหิตสูง"
    r = preprocess('ที่ได้รับแจ้งจากผู้แจ้ง"มะเร็งลำไส้ใหญ่"')
    assert r["is_reported"] and r["text"] == "มะเร็งลำไส้ใหญ่" and r["n_segments"] == 1


def test_spatial_from_is_not_causal():
    assert [s["role"] for s in split_causes("ตกจากที่สูง")] == ["single"]
    assert [s["role"] for s in split_causes("พลัดตกจากหลังคาบ้าน")] == ["single"]
    segs = split_causes("บาดเจ็บที่ศีรษะเนื่องจากตกจากที่สูง")
    assert segs[-1] == {"text": "ตกจากที่สูง", "role": "underlying", "level": 1}


def test_causal_tok_jaak_still_splits():
    # "ความดันตกจากติดเชื้อ" = ความดันตก เพราะ ติดเชื้อ (เป็นเหตุจริง)
    segs = split_causes("ความดันตกจากติดเชื้อในกระแสเลือด")
    assert [s["role"] for s in segs] == ["immediate", "underlying"]


def test_relative_tham_hai_is_not_causal():
    segs = split_causes("ติดเชื้อไวรัสที่ทำให้ภูมิต้านทานต่ำ")
    assert len(segs) == 1 and segs[0]["text"] == "ติดเชื้อไวรัสที่ทำให้ภูมิต้านทานต่ำ"


def test_trailing_junk_without_breaking_words():
    segs = split_causes("ขาดออกซิเจนจากบาดแผลกดทับเป็นผล")
    assert [s["text"] for s in segs] == ["ขาดออกซิเจน", "บาดแผลกดทับ"]


def test_underlying_key_merges_prefixes():
    assert preprocess("การจมน้ำ")["underlying_key"] == preprocess("จมน้ำ")["underlying_key"] == "จมน้ำ"
    assert preprocess("ไตวายจากโรคเบาหวาน")["underlying_key"] == "เบาหวาน"


def test_new_spelling_rules():
    assert normalize_medical("อวัยวะภายในฉีดขาด") == "อวัยวะภายในฉีกขาด"
    assert normalize_medical("รถจักยานยนต์") == "รถจักรยานยนต์"
    assert normalize_medical("รถจักรยายนต์") == "รถจักรยานยนต์"
    assert normalize_medical("เส้นเลือดหัวใจตีป") == "เส้นเลือดหัวใจตีบ"


def test_jaakaan_typo():
    segs = split_causes(normalize_medical("กรวยไตอักเสบจาการติดเชื้อ"))
    assert [s["text"] for s in segs] == ["กรวยไตอักเสบ", "การติดเชื้อ"]


def test_spatial_always_places():
    # กริยาอื่นนอกจาก "ตก" + สถานที่ที่ไม่มีทางเป็นโรค → ไม่แยก
    for t in ["ฆ่าตัวตายโดยการกระโดดจากที่สูง", "อุบัติเหตุจากที่สูง", "คกจากที่สูง", "ตกกระแทรกจากที่สูง"]:
        assert [s["role"] for s in split_causes(t)] == ["single"], t
    segs = split_causes("กระดูกคอหักจากการกระแทกจากที่สูง")
    assert segs[-1]["text"] == "การกระแทกจากที่สูง"


def test_falling_object_is_causal():
    # ต้นไม้ล้มทับ = สาเหตุจริง ต้องแยก
    segs = split_causes("ศีรษะได้รับบาดเจ็บอย่างรุนแรงจากต้นไม้ล้มทับ")
    assert [s["text"] for s in segs] == ["ศีรษะได้รับบาดเจ็บอย่างรุนแรง", "ต้นไม้ล้มทับ"]
    assert [s["role"] for s in split_causes("กระโดดลงมาจากตึก")] == ["single"]
