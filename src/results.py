"""results: บันทึกผลการทดลองลง reports/results.csv (README หัวข้อ 10) แถวเดียวต่อรหัสการทดลอง"""

from __future__ import annotations

import datetime as dt

import pandas as pd

import config

COLS = ["code", "model", "feature", "dev_macroF1_chapter", "dev_top1_3char", "dev_top5_3char", "dev_mrr",
        "test_macroF1", "test_top5", "train_time_s", "label_source", "note", "notebook", "updated"]


def log_result(code: str, **fields) -> pd.DataFrame:
    path = config.REPORTS / "results.csv"
    df = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=COLS)
    row = {c: "" for c in COLS}
    if (df["code"] == code).any():
        row.update(df.loc[df["code"] == code].iloc[0].fillna("").to_dict())
    row.update({k: (f"{v:.4f}" if isinstance(v, float) else str(v)) for k, v in fields.items()})
    row["code"], row["updated"] = code, dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    df = pd.concat([df[df["code"] != code], pd.DataFrame([row])], ignore_index=True)[COLS]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df
