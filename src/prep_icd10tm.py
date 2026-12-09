"""
prep_icd10tm: ทำความสะอาดฐานข้อมูล ICD-10-TM 2012 ของ THCC

อินพุต:  data/raw/db10-tm2012 update 13112013.xlsx
เอาต์พุต: data/dictionary/icd10tm_2012_clean.csv

รัน: python src/prep_icd10tm.py
"""

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

# ช่วงรหัสของแต่ละ chapter (ICD-10 WHO)
CHAPTERS = [
    ("I", "A00", "B99", "Certain infectious and parasitic diseases"),
    ("II", "C00", "D48", "Neoplasms"),
    ("III", "D50", "D89", "Diseases of the blood and immune mechanism"),
    ("IV", "E00", "E90", "Endocrine, nutritional and metabolic diseases"),
    ("V", "F00", "F99", "Mental and behavioural disorders"),
    ("VI", "G00", "G99", "Diseases of the nervous system"),
    ("VII", "H00", "H59", "Diseases of the eye and adnexa"),
    ("VIII", "H60", "H95", "Diseases of the ear and mastoid process"),
    ("IX", "I00", "I99", "Diseases of the circulatory system"),
    ("X", "J00", "J99", "Diseases of the respiratory system"),
    ("XI", "K00", "K93", "Diseases of the digestive system"),
    ("XII", "L00", "L99", "Diseases of the skin and subcutaneous tissue"),
    ("XIII", "M00", "M99", "Diseases of the musculoskeletal system"),
    ("XIV", "N00", "N99", "Diseases of the genitourinary system"),
    ("XV", "O00", "O99", "Pregnancy, childbirth and the puerperium"),
    ("XVI", "P00", "P96", "Certain conditions originating in the perinatal period"),
    ("XVII", "Q00", "Q99", "Congenital malformations and chromosomal abnormalities"),
    ("XVIII", "R00", "R99", "Symptoms, signs and ill-defined conditions"),
    ("XIX", "S00", "T98", "Injury, poisoning and other external-cause consequences"),
    ("XX", "V01", "Y98", "External causes of morbidity and mortality"),
    ("XXI", "Z00", "Z99", "Factors influencing health status"),
    ("XXII", "U00", "U99", "Codes for special purposes"),
]
CHAPTER_TITLE = {num: title for num, _, _, title in CHAPTERS}
CHAPTER_ORDER = [num for num, _, _, _ in CHAPTERS]


def chapter_of(code3: str):
    for num, lo, hi, _ in CHAPTERS:
        if lo <= code3 <= hi:
            return num
    return None


def build(src=config.RAW_THCC, out=config.DICT_THCC) -> pd.DataFrame:
    d = pd.read_excel(src, dtype=str)
    d.columns = ["code", "desc"]
    d["code"] = d["code"].str.strip().str.replace(".", "", regex=False)  # 7 รหัสมีจุดปน
    d["desc"] = d["desc"].str.strip().map(lambda s: re.sub(r"\s+", " ", s))
    d = d.drop_duplicates("code")

    d["code_dot"] = d["code"].map(lambda c: c if len(c) == 3 else c[:3] + "." + c[3:])
    d["code3"] = d["code"].str[:3]
    d["code4"] = d["code"].str[:4]
    d["chapter"] = d["code3"].map(chapter_of)
    d["chapter_title"] = d["chapter"].map(CHAPTER_TITLE)
    d["ill_defined"] = d["chapter"].eq("XVIII")
    d["asterisk_ref"] = d["desc"].str.extract(r"\(([A-Z]\d\d\.?\d?\*)\)")[0]
    d["desc_clean"] = d["desc"].str.replace(r"\s*\([A-Z]\d\d[\.\d\-]*\*\)", "", regex=True)

    cols = ["code", "code_dot", "code3", "code4", "chapter", "chapter_title",
            "desc", "desc_clean", "asterisk_ref", "ill_defined"]
    d = d[cols].sort_values("code").reset_index(drop=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False, encoding="utf-8-sig")
    return d


if __name__ == "__main__":
    df = build()
    print(f"THCC 2012: {len(df):,} รหัส, {df['code3'].nunique():,} หมวด 3 หลัก -> {config.DICT_THCC}")
