"""
build_icd_dict: สร้างพจนานุกรม ICD-10-TM ไทย-อังกฤษ

อินพุต:
  data/raw/diagnosis.csv                     ชื่อไทย/อังกฤษ ตามมาตรฐาน 43 แฟ้ม
                                             (github.com/dev-ict-moph/standard-code)
  data/dictionary/icd10tm_2012_clean.csv     จาก prep_icd10tm.py
เอาต์พุต:
  data/dictionary/icd10tm_th_en.csv          ทุกรหัส
  data/dictionary/icd10tm_th_en_4char.csv    ระดับ 3-4 หลัก (พจนานุกรมหลัก)

รัน: python src/build_icd_dict.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from prep_icd10tm import CHAPTER_TITLE, chapter_of  # noqa: E402


def _norm(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()


def build(diag=config.RAW_43F, thcc=config.DICT_THCC,
          out_full=config.DICT_FULL, out_4=config.DICT_4CHAR):
    f = pd.read_csv(diag, dtype=str, encoding="utf-8-sig")
    f.columns = ["code", "name_th", "name_en"]
    f["code"] = f["code"].str.strip().str.replace(".", "", regex=False)
    f["name_th"], f["name_en"] = _norm(f["name_th"]), _norm(f["name_en"])
    f = f.drop_duplicates("code")
    # ชื่อไทยที่ยังเป็นภาษาอังกฤษ (ยังไม่ได้แปล) ให้ถือว่าว่าง
    f["th_missing"] = ~f["name_th"].str.contains("[ก-๙]")
    f.loc[f["th_missing"], "name_th"] = ""

    thcc_codes = set(pd.read_csv(thcc, dtype=str)["code"])
    f["in_thcc2012"] = f["code"].isin(thcc_codes)

    f["code3"] = f["code"].str[:3]
    f["code4"] = f["code"].str[:4]
    f["code_dot"] = f["code"].map(lambda c: c if len(c) == 3 else c[:3] + "." + c[3:])
    f["chapter"] = f["code3"].map(chapter_of)
    f["chapter_title"] = f["chapter"].map(CHAPTER_TITLE)
    f["ill_defined"] = f["chapter"].eq("XVIII")
    has_child = set(f.loc[f["code"].str.len() > 3, "code3"])
    f["is_heading"] = (f["code"].str.len() == 3) & f["code"].isin(has_child)

    cat = f[f["code"].str.len() == 3].set_index("code")
    f["code3_th"] = f["code3"].map(cat["name_th"])
    f["code3_en"] = f["code3"].map(cat["name_en"])

    cols = ["code", "code_dot", "code3", "code4", "chapter", "chapter_title",
            "name_th", "name_en", "code3_th", "code3_en",
            "is_heading", "ill_defined", "th_missing", "in_thcc2012"]
    f = f[cols].sort_values("code").reset_index(drop=True)
    f4 = f[f["code"].str.len() <= 4].reset_index(drop=True)

    Path(out_full).parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(out_full, index=False, encoding="utf-8-sig")
    f4.to_csv(out_4, index=False, encoding="utf-8-sig")
    return f, f4


if __name__ == "__main__":
    full, four = build()
    print(f"ทุกรหัส {len(full):,} (มีชื่อไทย {(~full['th_missing']).sum():,}) | "
          f"ระดับ 3-4 หลัก {len(four):,} (มีชื่อไทย {(~four['th_missing']).sum():,})")
