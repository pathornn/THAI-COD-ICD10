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


# ---------------- v1.3 ----------------
from preprocess import dict_key, extract_codes, to_dict_terms  # noqa: E402


def test_v13_spelling_from_eda():
    assert normalize_medical("กล้ามเนื้อหังใจขาดเลือดเฉีบยพลัน") == "กล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน"
    assert preprocess("ขาดเเลือด")["text"] == "ขาดเลือด"
    assert normalize_medical("อุบัติเหตุรถมอเตอร์ไชด์ชนรถกะบะ") == "อุบัติเหตุรถมอเตอร์ไซค์ชนรถกระบะ"
    assert normalize_medical("เลือดออกในช่องเยื้อหุ้มปอด") == "เลือดออกในช่องเยื่อหุ้มปอด"
    assert normalize_medical("สัณนิษฐานว่ามะร็งปอด") == "สันนิษฐานว่ามะเร็งปอด"
    assert normalize_medical("ขับขี่รถจักรยานต์ชน") == "ขับขี่รถจักรยานยนต์ชน"
    assert normalize_medical("อุบัติเหติจราจร") == "อุบัติเหตุจราจร"


def test_v13_spelling_keeps_valid_words():
    for w in ["ฉับพลัน", "เยื้องศูนย์", "เฉียบพลัน", "จักรยานยนต์", "ยานยนต์", "แอลกอฮอล์", "ไม่ปรากฏ"]:
        assert normalize_medical(w) == w


def test_extract_embedded_code():
    assert extract_codes("หัวใจล้มเหลว (I50.9)") == ("หัวใจล้มเหลว", "I509")
    assert extract_codes("ลำไส้อุดตัน K 56.6") == ("ลำไส้อุดตัน", "K566")
    assert extract_codes("ขาดวิตามินB12")[1] == ""
    assert extract_codes("ติดเชื้อโควิด19")[1] == ""
    r = preprocess("ปอดติดเชื้อ J18.9")
    assert r["embedded_code"] == "J189" and "J18" not in r["text"]


def test_v13_flags():
    assert preprocess("ไม่ปรากฎเหตุ")["is_unknown"]
    assert not preprocess("มะเร็งปากมดลูก ไม่ระบุรายละเอียด")["is_unknown"]
    assert preprocess("มีโรคประจำตัวเบาหวาน")["has_history"]


def test_synonyms_and_dict_key_meet():
    assert to_dict_terms("เส้นเลือดในสมองแตก") == "เลือดออกในสมอง"
    assert to_dict_terms("มะเร็งปอด") == "เนื้องอกร้ายของปอด"
    assert preprocess("หัวใจวาย")["underlying_dict_key"] == dict_key("หัวใจล้มเหลว ไม่ระบุรายละเอียด")
    assert preprocess("ติดเชื้อในกระแสโลหิต")["underlying_dict_key"] == dict_key("การติดเชื้อในกระแสเลือด ไม่ระบุชนิด")
    assert preprocess("ภาวะชราภาพ")["underlying_dict_key"] == dict_key("วัยชรา")


# ---------------- v1.4 ----------------
def test_v14_lm_discovered_typos():
    assert normalize_medical("ไขมันในเสันเลือด") == "ไขมันในเส้นเลือด"
    assert normalize_medical("กระเพาะอาหารอักเสษ") == "กระเพาะอาหารอักเสบ"
    assert normalize_medical("ภาวะหัวใขล้มเหลว") == "ภาวะหัวใจล้มเหลว"
    assert preprocess("กล้ามเนื้อหัวใจขาดเลือดเเฉียบพลัน")["text"] == "กล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน"
    assert normalize_medical("ระบบไหลเวียและหายใจล้มเหลว") == "ระบบไหลเวียนและหายใจล้มเหลว"


def test_v14_regex_rules_keep_valid_words():
    for w in ["ไหลเวียน", "โลหิต", "ทำให้", "ทำใหญ่", "รถยนต์", "อากาศ", "อวกาศ", "ติดเชื้อ"]:
        assert normalize_medical(w) == w


def test_v14_tokenize_chest_cavity():
    assert "ช่องอก" in tokenize("เลือดออกในช่องอกและช่องท้อง")


def test_v14_dict_key_ignores_severity():
    assert dict_key("ปอดบวม ไม่ระบุรายละเอียด") == preprocess("ปอดอักเสบรุนแรง")["underlying_dict_key"]
    assert preprocess("ไตวายเฉียบพลัน")["underlying_dict_key"] != preprocess("ไตวายเรื้อรัง")["underlying_dict_key"]


def test_v14_regex_rules_do_not_glue_letters():
    assert normalize_medical("เลือดออกใต้เหยื่อหุ้มสมอง") == "เลือดออกใต้เยื่อหุ้มสมอง"
    assert normalize_medical("ติดเชื้นในระบบทางเดินปัสสาวะ") == "ติดเชื้อในระบบทางเดินปัสสาวะ"
    assert normalize_medical("ทำใหม่") == "ทำใหม่"
    assert "รถยนต์ร" not in normalize_medical("อุบัติเหตุทางรถยนตร")
    assert normalize_medical("ความดันโลหิ่ต่ำ") != "ความดันโลหิต่ต่ำ"
    assert normalize_medical("แรงจนทำใหัระบบ") == "แรงจนทำให้ระบบ"
    assert normalize_medical("ติดเชื้อฉวยโอกาศ").endswith("โอกาศ")


def test_new_forward_connectors():
    # คำเชื่อมย้อนทิศที่เพิ่มหลังทดสอบลำดับคำ: "A นำไปสู่ B" → A เป็นสาเหตุพื้นฐาน
    for t in ["ความดันโลหิตสูงนำไปสู่เลือดออกในสมอง", "ความดันโลหิตสูงก่อให้เกิดเลือดออกในสมอง",
              "ความดันโลหิตสูงเป็นเหตุให้เลือดออกในสมอง", "ความดันโลหิตสูง จนนำไปสู่เลือดออกในสมอง"]:
        assert preprocess(t, do_tokenize=False)["underlying"] == "ความดันโลหิตสูง", t


def test_trailing_and_leading_connectors_removed():
    assert preprocess("กระดูกคอหัก เป็นเหตุให้เสียชีวิต", do_tokenize=False)["text"] == "กระดูกคอหัก"
    assert preprocess("สันนิษฐานว่าเกิดจากหัวใจเต้นผิดจังหวะ", do_tokenize=False)["text"] == "หัวใจเต้นผิดจังหวะ"


def test_dictionary_phrases_not_split():
    # "เพราะ" และ "มีภาวะแทรกซ้อน" อยู่ในชื่อโรคของพจนานุกรม ICD จึงไม่ใช้เป็นตัวเชื่อม
    assert preprocess("เนื้อสมองตายเพราะขาดเลือด", do_tokenize=False)["n_segments"] == 1
    assert preprocess("มะเร็งที่กระเพราะอาหาร", do_tokenize=False)["n_segments"] == 1
