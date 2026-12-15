"""gold: โหลด label ของ gold standard อย่างปลอดภัย (ไม่เปิด test ก่อน 08)

แหล่ง label
    "gold"  : data/gold/train.csv + dev.csv จาก 00 Part D (ตรวจ/ตัดสินแล้ว)
    "draft" : annotated_A.xlsx / annotate_A.xlsx (ยังไม่ผ่านการตรวจ → ผลชั่วคราว)
    "auto"  : ใช้ gold ถ้ามี ไม่งั้น draft
"""

from __future__ import annotations

import pandas as pd

import config

TRUE = {"Y", "TRUE", "1", "YES"}


def _norm_code(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.upper().str.replace(r"[.\s]", "", regex=True)


def load_labels(source: str = "auto", splits=("train", "dev"), allow_test: bool = False) -> tuple[pd.DataFrame | None, str | None]:
    """allow_test=True ใช้ได้เฉพาะใน 08_evaluation_app (วัดผล test ครั้งเดียว หลังเลือกโมเดลจาก dev แล้ว)"""
    assert "test" not in splits or allow_test, "test เปิดได้เฉพาะใน 08_evaluation_app"
    split = pd.read_csv(config.GOLD / "split_ids.csv")
    ids = set(split.loc[split["split"].isin(splits), "id"])
    has_gold = all((config.GOLD / f"{k}.csv").exists() for k in splits)
    lab, src = None, None
    if source == "gold" or (source == "auto" and has_gold):
        lab = pd.concat([pd.read_csv(config.GOLD / f"{k}.csv", dtype={"ucod_code": str}).assign(split=k) for k in splits])
        src = "gold"
    else:
        for name in ("annotated_A.xlsx", "annotate_A.xlsx", "annotate_A_claude_draft.xlsx"):
            p = config.GOLD / name
            if not p.exists():
                continue
            x = pd.read_excel(p, sheet_name="annotate")
            x = x[x["id"].isin(ids)].copy()                     # ตัดแถวที่ไม่ใช่ split ที่ขอทิ้งทันที
            x["ucod_code"] = _norm_code(x["ucod_code"])
            if (x["ucod_code"] != "").sum() == 0:
                continue
            lab, src = x.merge(split[["id", "split"]], on="id"), f"draft ({name})"
            break
    if lab is None:
        return None, None
    lab["ucod_code"] = _norm_code(lab["ucod_code"])
    for c in ("ill_defined", "uncodable"):
        if c in lab:
            lab[c] = lab[c].astype(str).str.upper().isin(TRUE)
    lab = lab[lab["ucod_code"] != ""].copy()
    lab["code3"] = lab["ucod_code"].str[:3]
    return lab.reset_index(drop=True), src
