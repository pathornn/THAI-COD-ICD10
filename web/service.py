"""CODA service: ห่อระบบให้รหัส (src/predict.py) ให้หน้าเว็บเรียกใช้

ทุกอย่างที่เกี่ยวกับโมเดลอยู่ในไฟล์นี้: ให้รหัส, คำอธิบาย, ข้อความคล้ายกัน, ตรวจคำ/เติมคำ, ค้นพจนานุกรม, งาน batch
"""

from __future__ import annotations

import io
import json
import os
import re
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

import config
import preprocess as pp

# ชื่อหมวดภาษาไทย (ICD-10) และช่วงรหัส
CHAPTERS = {
    "I": ("โรคติดเชื้อและปรสิตบางชนิด", "A00–B99"), "II": ("เนื้องอก", "C00–D48"),
    "III": ("โรคเลือดและอวัยวะสร้างเลือด และภูมิคุ้มกันบางชนิด", "D50–D89"),
    "IV": ("โรคต่อมไร้ท่อ โภชนาการ และเมตะบอลิซึม", "E00–E90"), "V": ("ความผิดปกติทางจิตและพฤติกรรม", "F00–F99"),
    "VI": ("โรคระบบประสาท", "G00–G99"), "VII": ("โรคตาและอวัยวะเคียงลูกตา", "H00–H59"),
    "VIII": ("โรคหูและปุ่มกกหู", "H60–H95"), "IX": ("โรคระบบไหลเวียนโลหิต", "I00–I99"),
    "X": ("โรคระบบหายใจ", "J00–J99"), "XI": ("โรคระบบย่อยอาหาร", "K00–K93"),
    "XII": ("โรคผิวหนังและเนื้อเยื่อใต้ผิวหนัง", "L00–L99"), "XIII": ("โรคระบบกล้ามเนื้อ โครงร่าง และเนื้อยึดเสริม", "M00–M99"),
    "XIV": ("โรคระบบสืบพันธุ์และทางเดินปัสสาวะ", "N00–N99"), "XV": ("การตั้งครรภ์ การคลอด และระยะหลังคลอด", "O00–O99"),
    "XVI": ("ภาวะบางอย่างที่เกิดในระยะปริกำเนิด", "P00–P96"), "XVII": ("รูปผิดปกติแต่กำเนิดและโครโมโซมผิดปกติ", "Q00–Q99"),
    "XVIII": ("อาการและสิ่งผิดปกติที่มิได้จำแนกไว้ที่อื่น", "R00–R99"),
    "XIX": ("การบาดเจ็บ การเป็นพิษ และผลจากสาเหตุภายนอก", "S00–T98"),
    "XX": ("สาเหตุภายนอกของการป่วยและการตาย", "V01–Y98"), "XXI": ("ปัจจัยที่มีผลต่อสถานะสุขภาพ", "Z00–Z99"),
    "XXII": ("รหัสเพื่อวัตถุประสงค์พิเศษ", "U00–U99"),
}
CH_ORDER = list(CHAPTERS)

REASON_TEXT = {
    "empty": "ข้อความว่าง / อ่านไม่ได้",
    "mechanism": "ระบุแค่กลไกการตาย",
    "unknown": "ไม่ทราบสาเหตุ",
    "senility": "ชราภาพ",
    "illdef": "ข้อความระบุไม่ชัดเจน",
    "low_conf": "ความมั่นใจต่ำกว่าเกณฑ์",
    "disagree": "สองวิธีให้ผลไม่ตรงกัน",
    "listed": "หลายภาวะ ไม่มีคำเชื่อม",
    "x59": "บาดเจ็บแต่ไม่ระบุสาเหตุภายนอก",
    "with": "ลำดับเหตุการณ์ไม่ชัด (“ร่วมกับ”)",
    "hedged": "แพทย์ระบุแบบสันนิษฐาน",
}
REASON_DETAIL = {
    "mechanism": "ข้อความบอกว่าเสียชีวิตอย่างไร แต่ไม่บอกโรคหรือการบาดเจ็บที่เป็นต้นเหตุ ตามกฎขององค์การอนามัยโลกจึงใช้เป็นสาเหตุการตายพื้นฐานไม่ได้",
    "unknown": "แพทย์ระบุว่าไม่ทราบสาเหตุ ถ้าไม่มีข้อมูลเพิ่มจะให้รหัสในหมวด R (สาเหตุไม่ชัดเจน)",
    "senility": "ชราภาพใช้เป็นสาเหตุพื้นฐานได้เมื่อไม่มีโรคอื่นเท่านั้น ควรตรวจว่ามีโรคประจำตัวหรือไม่",
    "illdef": "ตัวตรวจข้อความไม่ชัดเจนเห็นว่าข้อความนี้ให้รหัสสาเหตุพื้นฐานได้ยาก",
    "low_conf": "ความมั่นใจของหมวดต่ำกว่าเกณฑ์ที่ตั้งไว้ (เลือกจากชุดพัฒนาให้ค่าความแม่นยำของรหัสที่ให้อัตโนมัติไม่ต่ำกว่า 95%)",
    "disagree": "โมเดลกับการค้นพจนานุกรมเสนอรหัสต่างหมวดกัน ควรดูทั้งสองทาง",
    "listed": "มีหลายภาวะคั่นด้วยจุลภาคหรือ “และ” โดยไม่บอกว่าอะไรเป็นเหตุของอะไร",
    "x59": "เป็นการบาดเจ็บแต่ไม่ระบุว่าเกิดจากอะไร (อุบัติเหตุ ทำร้าย ทำร้ายตนเอง)",
    "with": "คำว่า “ร่วมกับ” ไม่บอกลำดับเหตุ ระบบเดาว่าภาวะแรกเป็นสาเหตุพื้นฐาน",
    "hedged": "แพทย์ใช้คำว่าสันนิษฐาน/น่าจะ ระบบตัดคำนี้ออกก่อนวิเคราะห์",
}
STATUS_TEXT = {"auto": "อัตโนมัติ", "review": "รอตรวจ", "asked": "รอข้อมูลแพทย์", "confirmed": "ยืนยันแล้ว", "empty": "อ่านไม่ได้"}

MECH_WORDS = "หัวใจหยุดเต้น, หายใจล้มเหลว, ระบบไหลเวียนล้มเหลว, ชราภาพ, ไม่ทราบสาเหตุ"
EXTERNAL = re.compile(r"อุบัติเหตุ|จราจร|รถ|ถูกชน|ชนกับ|(?<!แ)ตก(?:จาก|ลง|น้ำ|ต้นไม้|บันได)|ล้ม(?!เหลว)|จมน้ำ|ไฟฟ้า|ยิง|กระสุน|ถูกแทง|ทำร้าย"
                      r"|ผูกคอ|แขวนคอ|ฆ่าตัวตาย|ยาฆ่า|สารพิษ|ไฟไหม้|ถูกงู|สุนัขกัด")
LONG_TEXT = 60


def ch_info(ch: str) -> dict:
    th, rng = CHAPTERS.get(ch, ("", ""))
    return {"code": ch, "th": th, "range": rng}


class CodaService:
    def __init__(self, store, cache_dir: Path):
        self.store = store
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()          # โมเดล Keras/TF ใช้ทีละงาน
        self.state = {"ready": False, "stage": "เริ่มต้น", "error": None, "spell": False, "similar": False}
        self.pipe = None
        self.v2 = None
        self.sim = None
        self.jobs_cancel: set[str] = set()

    # ================================================================== โหลดโมเดล
    def load(self):
        try:
            t0 = time.time()
            self.state["stage"] = "กำลังโหลดโมเดลรุ่นที่ 1 และพจนานุกรม ICD-10-TM"
            from predict import CodingPipeline
            self.pipe = CodingPipeline(attention=False, explain_lr=True, spell=True)
            d = pd.read_csv(config.DICT_4CHAR, dtype=str, keep_default_na=False)
            d["is_heading"] = d["is_heading"].astype(str).str.lower() == "true"
            d["ill_defined"] = d["ill_defined"].astype(str).str.lower() == "true"
            d_model = d                              # โมเดล v2 ใช้ชื่อตามพจนานุกรมเดิม (ตรงกับตอนฝึก)
            d = self._apply_name_fixes(d.copy())     # หน้าเว็บและไฟล์ส่งออกใช้ชื่อไทยที่เติม/แก้แล้ว
            self.dict = d
            self.code3_rows = {c: g for c, g in d.groupby("code3", sort=False)}
            heads = d[d["is_heading"]].drop_duplicates("code3")
            self.code3_th = dict(zip(heads["code3"], heads["code3_th"].where(heads["code3_th"] != "", heads["code3_en"])))
            self.code3_en = dict(zip(heads["code3"], heads["code3_en"]))
            for c3, g in d.groupby("code3", sort=False):   # รหัส 3 หลักที่ไม่มีแถวหัวข้อ (เช่น B24 C61 U07) ให้มีชื่อไทยและค้นเจอ
                if c3 not in self.code3_th:
                    r0 = g.iloc[0]
                    self.code3_th[c3] = r0["code3_th"] or r0["name_th"] or r0["code3_en"] or r0["name_en"]
                    self.code3_en[c3] = r0["code3_en"] or r0["name_en"]
            self.code3_ch = dict(zip(d["code3"], d["chapter"]))
            self.code3_ch["X59"] = "XX"
            self.code3_th.setdefault("X59", self.pipe.name3.get("X59", ""))
            self.code4 = {r.code: (r.code_dot, r.name_th or r.name_en, r.name_en, r.code3) for r in d.itertuples()}
            self.code3_illdef = set(d.loc[d["ill_defined"], "code3"])
            # ชื่อ feature ของ LR (ใช้อธิบาย) เก็บไว้ครั้งเดียว
            if self.pipe.lr is not None:
                self.lr_names = np.r_[self.pipe.lr["char_vec"].get_feature_names_out(), self.pipe.lr["word_vec"].get_feature_names_out()]
                self.lr_nchar = len(self.pipe.lr["char_vec"].get_feature_names_out())
                self.lr_classes = list(self.pipe.lr["clf"].classes_)
            v2dir = Path(os.environ.get("CODA_V2_DIR", config.MODELS / "coda_v2"))
            if (v2dir / "coda_v2_rankers.json").exists():
                self.state["stage"] = "กำลังโหลดโมเดลรุ่นที่ 2 (ตัวจัดอันดับรหัส 3 หลักและตัวที่ 4) และสร้างดัชนีคลังข้อความ"
                try:
                    from ranker_v2 import CodaV2
                    self.pipe.icd.k = 200
                    self.v2 = CodaV2(v2dir, pp, d_model, config.DATA / "weak" / "weak_labels.parquet", self.cache_dir, self.lock)
                except Exception as e:  # noqa: BLE001
                    self.v2 = None
                    self.state["v2_error"] = f"{type(e).__name__}: {e}"
            self.state["engine"] = "CODA v2" if self.v2 else "D1"
            self.state["engine_th"] = "รุ่นที่ 2" if self.v2 else "รุ่นที่ 1"
            self.state["stage"] = "อุ่นเครื่องโมเดล"
            self.analyze(["ปอดอักเสบ"])
            self.state.update(ready=True, stage="พร้อมใช้งาน", load_seconds=round(time.time() - t0, 1),
                              thresholds=self.pipe.sel, label_source=self.pipe.sel.get("label_source", ""))
            # ส่วนเสริม: ตรวจคำ/เติมคำ และดัชนีข้อความคล้ายกัน โหลดต่อเบื้องหลัง
            threading.Thread(target=self._load_extras, daemon=True).start()
        except Exception as e:  # noqa: BLE001
            self.state.update(error=f"{type(e).__name__}: {e}", stage="โหลดไม่สำเร็จ", trace=traceback.format_exc())

    def _load_extras(self):
        try:
            with self.lock:
                s = self.pipe.spell
            self.state["spell"] = s is not None
        except Exception as e:  # noqa: BLE001
            self.state["spell_error"] = f"{type(e).__name__}: {e}"
        try:
            self._build_similar()
            self.state["similar"] = True
        except Exception as e:  # noqa: BLE001
            self.state["similar_error"] = f"{type(e).__name__}: {e}"

    # ================================================================== ชื่อรหัสภาษาไทย
    @staticmethod
    def _apply_name_fixes(d: pd.DataFrame) -> pd.DataFrame:
        """เติมชื่อไทยที่พจนานุกรมไม่มี และแก้คำผิด จากไฟล์ name_th_fix.csv (ข้างไฟล์พจนานุกรม) ใช้เฉพาะการแสดงผล"""
        path = Path(os.environ.get("CODA_NAME_FIX", config.DICT_4CHAR.parent / "name_th_fix.csv"))
        if not path.exists():
            return d
        f = pd.read_csv(path, dtype=str, keep_default_na=False)
        f4 = f[f["ระดับ"] == "4"].set_index("รหัส")["ชื่อไทยที่ใช้"].to_dict()
        f3 = f[f["ระดับ"] == "3"].set_index("รหัส")["ชื่อไทยที่ใช้"].to_dict()
        hit = d["code_dot"].isin(f4)
        d.loc[hit, "name_th"] = d.loc[hit, "code_dot"].map(f4)
        for c3, name in f3.items():
            m = d["code3"] == c3
            old = d.loc[m, "code3_th"].iloc[0] if m.any() else ""
            d.loc[m, "code3_th"] = name
            d.loc[m & d["is_heading"] & d["name_th"].isin(["", old]), "name_th"] = name
        for c3, g in d[d["is_heading"]].groupby("code3"):      # หัวข้อที่แก้ชื่อในระดับ 4 (เช่น V68) ให้ชื่อหัวข้อตรงกัน
            if g["code_dot"].iloc[0] in f4:
                d.loc[d["code3"] == c3, "code3_th"] = f4[g["code_dot"].iloc[0]]
        return d

    def _code_name(self, code: str) -> str:
        c = code.replace(".", "")
        if c in self.code4:
            return self.code4[c][1]
        return self.code3_th.get(c[:3], "")

    # ================================================================== ให้รหัส
    def analyze(self, texts: list[str], k: int = 5, all_code4: bool | None = None) -> list[dict]:
        """แกนกลางของระบบ: ข้อความดิบ → ผลครบทุกอย่างที่หน้าเว็บใช้ (ใช้ทั้งรายข้อความและ batch)"""
        pipe = self.pipe
        P = [pp.preprocess(t) for t in texts]
        X = pipe.features(P)
        with self.lock:
            pch = pipe.d1.predict(X, batch_size=1024, verbose=0)
            p3 = pipe.d1c3.predict(X, batch_size=1024, verbose=0)
            _, raw4 = pipe.icd.search_prepared([p["underlying"] for p in P], [p["text"] for p in P], k3=k)
            ill = pipe.illdef_proba(P)
        thr = pipe.ill["thr"] if pipe.ill else 0.5
        ranked = self.v2.rank(P, raw4, ill, k) if self.v2 else None
        if all_code4 is None:
            all_code4 = len(texts) <= 5
        out = []
        for i, (t, p) in enumerate(zip(texts, P)):
            j = int(pch[i].argmax())
            ch, chp = pipe.chapters[j], float(pch[i, j])
            if ranked is not None and ranked[i]:
                pairs = ranked[i]
            else:
                pairs = [(pipe.codes[ti], float(p3[i, ti])) for ti in np.argsort(-p3[i])[:k]]
            cands = []
            for n, (c3, prob) in enumerate(pairs):
                if self.v2 and (n == 0 or all_code4):
                    code = self.v2.fourth(t, p, c3, raw4[i])
                    c4 = self._code4_info(code, c3, "model")
                else:
                    c4 = self.pick_code4(c3, raw4[i])
                cands.append({"rank": n + 1, "code3": c3, "th": self.code3_th.get(c3, pipe.name3.get(c3, "")),
                              "en": self.code3_en.get(c3, ""), "prob": prob,
                              "chapter": self.code3_ch.get(c3, ""), **c4})
            if self.v2 and cands:   # หมวดที่แสดง = หมวดของรหัสอันดับ 1, ความมั่นใจหมวดยังมาจาก D1
                top_ch = cands[0]["chapter"]
                if top_ch and top_ch != ch:
                    chp = float(pch[i, pipe.chapters.index(top_ch)]) if top_ch in pipe.chapters else 0.0
                    ch = top_ch
            dict4 = pipe._dedup(raw4[i], k)
            for dd in dict4:
                dd["code_dot"] = self.code4.get(dd["code"], (dd["code"],))[0]
                dd["name"] = self._code_name(dd["code"]) or dd.get("name", "")   # ชื่อไทยชุดที่แก้แล้ว
                dd["code3"] = dd["code"][:3]
                dd["chapter"] = self.code3_ch.get(dd["code"][:3], "")
            ill_flag = bool(ill[i] >= thr)
            auto = bool(chp >= pipe.sel["tau_chapter"] and not ill_flag and not p["is_empty"])
            r = {
                "text": t, "clean": p["text"], "normalized": p["norm"], "underlying": p["underlying"],
                "segments": p["segments"], "embedded_code": p["embedded_code"],
                "chapter": {**ch_info(ch), "prob": chp, "en": pipe.ch_title.get(ch, "")},
                "candidates": cands, "dictionary": dict4,
                "ill_defined": ill_flag, "ill_prob": float(ill[i]), "auto": auto,
                "flags": {"mechanism_only": self._mech_only(p), "unknown": p["is_unknown"], "senility": p["is_senility"],
                          "hedged": p["is_hedged"], "empty": p["is_empty"], "external": bool(EXTERNAL.search(p["text"]))},
            }
            r["reasons"] = self.reasons(r, p)
            r["status"] = "empty" if p["is_empty"] else ("auto" if auto else "review")
            r["confidence"] = self.confidence(r)
            r["chain"] = self.chain(p)
            out.append(r)
        return out

    @staticmethod
    def _mech_only(p):
        from predict import mechanism_only
        return bool(mechanism_only(p))

    def _code4_info(self, code: str, c3: str, src: str) -> dict:
        if code in self.code4:
            cd, th, en, _ = self.code4[code]
            return {"code4": cd, "code4_th": th, "code4_en": en, "code4_from": src}
        return {"code4": c3, "code4_th": self.code3_th.get(c3, ""), "code4_en": self.code3_en.get(c3, ""), "code4_from": "code3"}

    def pick_code4(self, c3: str, raw4) -> dict:
        """รหัส 4 หลักที่แนะนำภายใต้รหัส 3 หลัก: ใช้ผลค้นพจนานุกรมที่อยู่ใต้ c3 ก่อน ไม่มีก็ใช้ .9 (ไม่ระบุรายละเอียด)"""
        for code, _ in raw4:
            if code[:3] == c3 and len(code) > 3 and code in self.code4:
                cd, th, en, _ = self.code4[code]
                return {"code4": cd, "code4_th": th, "code4_en": en, "code4_from": "dictionary"}
        rows = self.code3_rows.get(c3)
        if rows is not None:
            kids = rows[~rows["is_heading"]]
            if len(kids):
                k9 = kids[kids["code"].str.endswith("9")]
                r = (k9 if len(k9) else kids).iloc[0]
                return {"code4": r["code_dot"], "code4_th": r["name_th"] or r["name_en"], "code4_en": r["name_en"], "code4_from": "default"}
        return {"code4": c3, "code4_th": self.code3_th.get(c3, ""), "code4_en": self.code3_en.get(c3, ""), "code4_from": "code3"}

    def reasons(self, r: dict, p: dict) -> list[dict]:
        keys = []
        if p["is_empty"]:
            keys.append("empty")
        else:
            if r["ill_defined"]:
                f = r["flags"]
                keys += [k for k, on in (("mechanism", f["mechanism_only"]), ("unknown", f["unknown"]), ("senility", f["senility"])) if on] or ["illdef"]
            if r["chapter"]["prob"] < self.pipe.sel["tau_chapter"]:
                keys.append("low_conf")
            d1 = r["candidates"][0]["code3"]
            if r["dictionary"] and r["dictionary"][0]["chapter"] and r["dictionary"][0]["chapter"] != self.code3_ch.get(d1):
                keys.append("disagree")
            if p["segments"] and all(s["role"] == "listed" for s in p["segments"]):
                keys.append("listed")
            if d1 == "X59":
                keys.append("x59")
            if "ร่วมกับ" in p["text"]:
                keys.append("with")
            if p["is_hedged"]:
                keys.append("hedged")
        return [{"key": k, "label": REASON_TEXT[k], "detail": REASON_DETAIL.get(k, "")} for k in dict.fromkeys(keys)]

    def confidence(self, r: dict) -> dict:
        v, tau = r["chapter"]["prob"], self.pipe.sel["tau_chapter"]
        if r["status"] == "empty":
            return {"level": "none", "value": 0.0, "label": "ไม่มีข้อความให้วิเคราะห์"}
        if r["ill_defined"]:
            return {"level": "low", "value": v, "label": f"ข้อความระบุไม่ชัด · ควรส่งตรวจ"}
        if v >= tau:
            return {"level": "high", "value": v, "label": f"ความมั่นใจหมวดสูง {v:.2f} · ไม่ต้องส่งตรวจ"}
        if v >= 0.5:
            return {"level": "medium", "value": v, "label": f"ความมั่นใจหมวดปานกลาง {v:.2f} · ควรตรวจ"}
        return {"level": "low", "value": v, "label": f"ความมั่นใจหมวดต่ำ {v:.2f} · ควรส่งตรวจ"}

    @staticmethod
    def chain(p: dict) -> dict:
        """ลำดับเหตุการณ์สำหรับแสดงผล + คำอธิบายกฎ WHO"""
        segs = p["segments"]
        if not segs:
            return {"kind": "empty", "levels": [], "note": ""}
        roles = {s["role"] for s in segs}
        levels: dict[int, list] = {}
        for s in segs:
            levels.setdefault(s["level"], []).append(s["text"])
        lv = [{"level": k, "role": next(s["role"] for s in segs if s["level"] == k), "texts": v} for k, v in sorted(levels.items())]
        u = p["underlying"]
        if roles <= {"single"}:
            note = "มีภาวะเดียว ระบบใช้ภาวะนี้เป็นสาเหตุการตายพื้นฐาน"
            kind = "single"
        elif roles <= {"listed"}:
            note = "หลายภาวะไม่มีคำเชื่อมเชิงเหตุ ระบบดูทุกภาวะรวมกัน ควรตรวจว่าภาวะใดเป็นต้นเหตุ"
            kind = "listed"
        else:
            note = f"กฎขององค์การอนามัยโลก: ภาวะที่เริ่มลำดับเหตุการณ์คือสาเหตุการตายพื้นฐาน ระบบจึงให้รหัสที่ “{u}”"
            kind = "chain"
        return {"kind": kind, "levels": lv, "underlying": u, "note": note}

    # ================================================================== คำอธิบาย
    def explain(self, text: str, code3: str, top: int = 5) -> dict:
        pipe = self.pipe
        if pipe.lr is None or code3 not in self.lr_classes:
            return {"available": False, "code3": code3,
                    "message": "รหัสนี้ไม่อยู่ในโมเดลอธิบาย (การถดถอยโลจิสติก) จึงแสดงเหตุผลรายคำไม่ได้"}
        p = pp.preprocess(text)
        xc = pipe.lr["char_vec"].transform([f"{p['underlying']} | {p['text']}"])
        xw = pipe.lr["word_vec"].transform([" ".join(p["tokens"])])
        X = sp.hstack([xc, xw]).tocsr()
        coef = pipe.lr["clf"].coef_
        row = self.lr_classes.index(code3)
        contrib = X.multiply(coef[row]).tocsr()
        idx, val = contrib.indices, contrib.data
        items = []
        for i, v in zip(idx, val):
            if abs(v) < 0.02:
                continue
            is_word = i >= self.lr_nchar
            name = self.lr_names[i].strip()
            items.append({"feature": name, "kind": "word" if is_word else "char", "value": float(v), "i": int(i)})
        words = [x for x in items if x["kind"] == "word"]
        pos = sorted([x for x in words if x["value"] > 0], key=lambda x: -x["value"])[:top]
        if len(pos) < 3:   # คำไม่พอ → เติมด้วยส่วนของคำ (char n-gram) ที่ยาวที่สุด
            chars = sorted([x for x in items if x["kind"] == "char" and x["value"] > 0 and len(x["feature"]) >= 3
                            and not re.match(r"[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E\s]", x["feature"])],
                           key=lambda x: (-len(x["feature"]), -x["value"]))
            pos += chars[: 3 - len(pos)]
        neg = sorted([x for x in words if x["value"] < 0], key=lambda x: x["value"])[:2]
        for x in neg:      # คำที่ฉุดลง ดึงไปทางรหัสไหน
            other = int(np.argmax(coef[:, x["i"]]))
            x["pulls_to"] = self.lr_classes[other] if self.lr_classes[other] != code3 else None
        for x in pos + neg:
            x.pop("i", None)
        return {"available": True, "code3": code3, "positive": pos, "negative": neg,
                "note": "น้ำหนักจากโมเดลอธิบาย (การถดถอยโลจิสติกบนค่าน้ำหนักคำ) = น้ำหนักของคำ × ค่าความสำคัญของคำในข้อความนี้"}

    # ================================================================== ข้อความคล้ายกัน
    def _build_similar(self, max_weak: int = 60000):
        cv = self.pipe.cv
        cache = self.cache_dir / "similar_index.npz"
        meta_p = self.cache_dir / "similar_index.json"
        src = [config.DATA / "weak" / "weak_labels.parquet", *sorted(config.GOLD.glob("annotate_*.xlsx"))]
        sig = [f"{s.name}:{s.stat().st_mtime:.0f}" for s in src if s.exists()]
        if cache.exists() and meta_p.exists():
            meta = json.load(open(meta_p, encoding="utf-8"))
            if meta.get("sig") == sig:
                self.sim = {"M": sp.load_npz(cache), "texts": meta["texts"], "codes": meta["codes"], "source": meta["source"]}
                return
        texts, codes, source = [], [], []
        try:   # ชุดอ้างอิง (ป้ายจากไฟล์ annotate)
            import gold
            lab, _ = gold.load_labels("auto", splits=("train", "dev", "test"), allow_test=True)
            if lab is not None and "text" in lab:
                lab = lab[(lab["ucod_code"].astype(str).str.len() >= 3)]
                for t, c in zip(lab["text"].astype(str), lab["ucod_code"].astype(str)):
                    texts.append(t); codes.append(c[:3]); source.append("ref")
        except Exception:  # noqa: BLE001
            pass
        wp = config.DATA / "weak" / "weak_labels.parquet"
        if wp.exists():
            w = pd.read_parquet(wp, columns=["text", "weak3"])
            w = w[(w["weak3"].fillna("") != "") & (w["text"].fillna("") != "")]
            top = w.groupby(["text", "weak3"]).size().reset_index(name="n").sort_values("n", ascending=False)
            top = top.drop_duplicates("text").head(max_weak)
            seen = set(texts)
            for t, c in zip(top["text"], top["weak3"]):
                if t not in seen:
                    texts.append(t); codes.append(c); source.append("weak")
        M = cv.transform(texts).tocsr().astype(np.float32)
        sp.save_npz(cache, M)
        json.dump({"sig": sig, "texts": texts, "codes": codes, "source": source}, open(meta_p, "w", encoding="utf-8"), ensure_ascii=False)
        self.sim = {"M": M, "texts": texts, "codes": codes, "source": source}

    def similar(self, text: str, k: int = 4) -> list[dict]:
        cv = self.pipe.cv
        p = pp.preprocess(text, do_tokenize=False)
        q = cv.transform([p["text"]])
        out = []
        dec = self.store.q("SELECT text, code3, code4 FROM decisions WHERE undone=0 ORDER BY id DESC LIMIT 2000")
        if dec:   # ข้อความที่ผู้ใช้เคยยืนยันเอง มาก่อน
            D = cv.transform([pp.preprocess(d["text"], do_tokenize=False)["text"] for d in dec])
            s = (D @ q.T).toarray().ravel()
            for j in np.argsort(-s)[:k]:
                if s[j] >= 0.55 and dec[j]["text"].strip() != text.strip():
                    out.append({"text": dec[j]["text"], "code": dec[j]["code4"] or dec[j]["code3"], "score": float(s[j]), "source": "user"})
        if self.sim is not None:
            s = (self.sim["M"] @ q.T.astype(np.float32)).toarray().ravel()
            for j in np.argsort(-s)[: k * 3]:
                t = self.sim["texts"][j]
                if t.strip() == text.strip() or any(o["text"] == t for o in out) or s[j] < 0.3:
                    continue
                out.append({"text": t, "code": self.sim["codes"][j], "score": float(s[j]), "source": self.sim["source"][j]})
                if len(out) >= k:
                    break
        return out[:k]

    # ================================================================== ตรวจคำ / เติมคำ ระหว่างพิมพ์
    def assist(self, text: str) -> dict:
        lex = pp.load_lexicon()
        res = {"spelling": [], "abbrev": [], "hints": [], "complete": [], "complete_after": "", "length": len(text),
               "too_long": len(text) > LONG_TEXT, "max_len": LONG_TEXT, "spell_ready": self.state["spell"]}
        if not text.strip():
            return res
        taken = []

        def free(a, b):
            return all(b <= x or a >= y for x, y in taken)

        for pat, rep in lex["spelling"]:
            for m in pat.finditer(text):
                if free(m.start(), m.end()):
                    sug = m.expand(rep) if isinstance(rep, str) else rep
                    if sug != m.group(0):
                        res["spelling"].append({"start": m.start(), "end": m.end(), "word": m.group(0), "suggest": sug, "source": "lexicon"})
                        taken.append((m.start(), m.end()))
        s = self.pipe.spell if self.state["spell"] else None
        if s is not None:
            sc, lm = s
            toks = pp.tokenize(text)
            try:
                _, changes = sc.correct_tokens(toks)
            except Exception:  # noqa: BLE001
                changes = []
            pos = 0
            for span, fix, _ in changes:
                a = text.find(span, pos)
                if a < 0:
                    a = text.find(span)
                if a >= 0 and free(a, a + len(span)):
                    res["spelling"].append({"start": a, "end": a + len(span), "word": span, "suggest": fix, "source": "lm"})
                    taken.append((a, a + len(span)))
                    pos = a + len(span)
            # เติมคำถัดไป
            ctx, prefix = toks, ""
            if toks and not text.endswith((" ", ",")) and (toks[-1] not in sc.legit or len(toks[-1]) <= 1):
                ctx, prefix = toks[:-1], toks[-1]
            try:
                nxt = lm.top_next(ctx, k=80)
            except Exception:  # noqa: BLE001
                nxt = []
            comp = []
            for w, prob in nxt:
                if w.startswith("<") or len(w) < 2 or sc.candidates.get(w, 0) < 30:
                    continue
                if prefix and (not w.startswith(prefix) or w == prefix):
                    continue
                if comp and prob < max(0.004, comp[0]["prob"] * 0.03):   # ตัดตัวเลือกที่แทบไม่มีโอกาส
                    break
                comp.append({"word": w, "insert": w[len(prefix):], "prob": float(prob)})
                if len(comp) == 5:
                    break
            res["complete"] = comp
            res["complete_after"] = "".join(ctx[-3:])
            res["prefix"] = prefix
        for pat, rep in lex["abbrev"]:
            for m in pat.finditer(text):
                res["abbrev"].append({"start": m.start(), "end": m.end(), "abbr": m.group(0).strip(), "expansion": rep})
        p = pp.preprocess(text, do_tokenize=False)
        res["normalized"] = p["norm"]
        if EXTERNAL.search(p["norm"]):
            res["hints"].append({"key": "external", "label": "มีสาเหตุภายนอก (อุบัติเหตุ/การบาดเจ็บ) · จะให้รหัสหมวด V–Y"})
        if p["is_hedged"]:
            res["hints"].append({"key": "hedged", "label": "มีคำสันนิษฐาน ระบบจะตัดออกก่อนวิเคราะห์"})
        if self._mech_only(p):
            res["hints"].append({"key": "mechanism", "label": "มีแต่กลไกการตาย อาจต้องขอข้อมูลเพิ่มจากแพทย์"})
        return res

    # ================================================================== พจนานุกรม
    def dict_search(self, q: str, chapter: str = "", synonyms: bool = True, limit: int = 30) -> dict:
        q = (q or "").strip()
        d = self.dict
        if not q:
            return {"query": q, "results": [], "total": 0}
        found: dict[str, dict] = {}

        def add(c3, score, match_code="", match_name="", how=""):
            if not c3 or c3 not in self.code3_th:
                return
            if chapter and self.code3_ch.get(c3) != chapter:
                return
            if c3 not in found or score > found[c3]["score"]:
                found[c3] = {"code3": c3, "th": self.code3_th.get(c3, ""), "en": self.code3_en.get(c3, ""),
                             "chapter": ch_info(self.code3_ch.get(c3, "")), "score": float(score),
                             "match_code": match_code, "match_name": match_name, "how": how,
                             "ill_defined": c3 in self.code3_illdef}

        code_q = re.fullmatch(r"([A-Za-z])\s*(\d{0,2})\.?(\d?)", q)
        if code_q:
            pre = (code_q.group(1) + code_q.group(2) + code_q.group(3)).upper()
            hit = d[d["code"].str.startswith(pre)]
            for r in hit.head(400).itertuples():
                add(r.code3, 2.0 - 0.001 * len(r.code), r.code_dot, r.name_th or r.name_en, "code")
        else:
            ql = q.lower()
            m = d[d["name_th"].str.contains(q, regex=False) | d["name_en"].str.lower().str.contains(ql, regex=False)]
            for r in m.head(600).itertuples():
                name = r.name_th if q in r.name_th else r.name_en
                bonus = 0.3 if name.lower().startswith(ql) else 0.0      # ขึ้นต้นด้วยคำค้น = ตรงกว่า
                bonus += 0.05 if r.is_heading else 0.0
                add(r.code3, 1.5 + bonus - min(len(name), 120) / 400, r.code_dot, name, "name")
            if synonyms and re.search(r"[\u0E00-\u0E7F]", q):   # ค้นแบบใกล้เคียงใช้ได้กับภาษาไทยเท่านั้น
                with self.lock:
                    _, raw = self.pipe.icd.search_prepared([pp.preprocess(q, do_tokenize=False)["underlying"] or q], [q], k3=limit)
                best = max((sc for _, sc in raw[0]), default=0)
                for code, score in raw[0]:
                    if code in self.code4 and score >= max(0.4, best * 0.5):
                        cd, th, en, c3 = self.code4[code]
                        add(c3, float(score), cd, th, "similar")
        res = sorted(found.values(), key=lambda x: -x["score"])
        return {"query": q, "results": res[:limit], "total": len(res)}

    def dict_code(self, code3: str) -> dict | None:
        code3 = code3.upper().replace(".", "")[:3]
        rows = self.code3_rows.get(code3)
        if rows is None:
            return None
        kids = rows[~rows["is_heading"]]
        ch = self.code3_ch.get(code3, "")
        return {"code3": code3, "th": self.code3_th.get(code3, ""), "en": self.code3_en.get(code3, ""),
                "chapter": {**ch_info(ch), "en": self.pipe.ch_title.get(ch, "")},
                "ill_defined": code3 in self.code3_illdef,
                "children": [{"code": r.code_dot, "th": r.name_th or r.name_en, "en": r.name_en,
                              "ill_defined": bool(r.ill_defined)} for r in kids.itertuples()]}

    def chapters(self) -> list[dict]:
        present = set(self.dict["chapter"])
        return [ch_info(c) for c in CH_ORDER if c in present]

    # ================================================================== batch
    @staticmethod
    def read_table(data: bytes, filename: str) -> pd.DataFrame:
        name = filename.lower()
        if name.endswith((".xlsx", ".xlsm", ".xls")):
            return pd.read_excel(io.BytesIO(data), dtype=str).fillna("")
        for enc in ("utf-8-sig", "cp874", "tis-620"):
            try:
                return pd.read_csv(io.BytesIO(data), dtype=str, encoding=enc).fillna("")
            except UnicodeDecodeError:
                continue
        raise ValueError("อ่านไฟล์ CSV ไม่ได้ ลองบันทึกเป็นรหัสอักขระ UTF-8 หรือไฟล์ Excel (.xlsx)")

    @staticmethod
    def guess_columns(df: pd.DataFrame) -> tuple[str, str]:
        thai = re.compile(r"[\u0E00-\u0E7F]")
        best, score = df.columns[0], -1.0
        for c in df.columns:
            s = df[c].astype(str).head(200)
            sc = s.map(lambda x: len(x) if thai.search(x) else 0).mean()
            if sc > score:
                best, score = c, sc
        idc = ""
        for c in df.columns:
            if c != best and re.search(r"(^|_)(id|no|เลข|รหัส|ลำดับ)", str(c), re.I):
                idc = c
                break
        return str(best), str(idc)

    def run_batch(self, job_id: str, df: pd.DataFrame, text_col: str, id_col: str, chunk: int = 64):
        st = self.store
        st.delete_rows(job_id)
        st.update_job(job_id, status="running", text_col=text_col, id_col=id_col, n_done=0, n_total=len(df),
                      started_at=time.time(), error=None)
        try:
            texts = df[text_col].astype(str).fillna("").tolist()
            originals = df.to_dict(orient="records")
            for a in range(0, len(texts), chunk):
                if job_id in self.jobs_cancel:
                    self.jobs_cancel.discard(job_id)
                    st.update_job(job_id, status="stopped", error="ยกเลิกโดยผู้ใช้", finished_at=time.time())
                    return
                R = self.analyze(texts[a:a + chunk])
                rows = []
                for n, r in enumerate(R):
                    i = a + n
                    ext = str(originals[i].get(id_col, "")) if id_col else str(i + 1)
                    rows.append(self.row_from_result(r, job_id, i + 1, ext, originals[i]))
                st.add_rows(rows)
                st.update_job(job_id, n_done=min(a + chunk, len(texts)))
            st.update_job(job_id, status="done", finished_at=time.time())
        except Exception as e:  # noqa: BLE001
            st.update_job(job_id, status="error", error=f"{type(e).__name__}: {e}", finished_at=time.time())

    def row_from_result(self, r: dict, job_id: str, row_no: int, ext_id: str, original: dict | None = None) -> dict:
        c = r["candidates"][0]
        d = r["dictionary"][0] if r["dictionary"] else {}
        return {"job_id": job_id, "row_no": row_no, "ext_id": ext_id, "text": r["text"], "underlying": r["underlying"],
                "chapter": r["chapter"]["code"], "chapter_prob": r["chapter"]["prob"], "code3": c["code3"], "code3_prob": c["prob"],
                "code4": c["code4"], "code4_name": c["code4_th"], "dict_code4": d.get("code_dot", ""), "dict_name": d.get("name", ""),
                "candidates": json.dumps([{k: x[k] for k in ("code3", "th", "prob", "code4", "code4_th")} for x in r["candidates"]], ensure_ascii=False),
                "reasons": json.dumps([x["key"] for x in r["reasons"]]), "ill_defined": int(r["ill_defined"]), "auto": int(r["auto"]),
                "status": r["status"], "final_code": c["code4"] if r["status"] == "auto" else None,
                "final_source": "auto" if r["status"] == "auto" else None, "question": None,
                "original": json.dumps(original or {}, ensure_ascii=False), "updated_at": time.time()}

    def export_job(self, job_id: str) -> bytes:
        SYS = "ระบบ_"      # คอลัมน์ที่ระบบเติม (คอลัมน์ไม่มีคำนำหน้า = คอลัมน์เดิมจากไฟล์ที่อัปโหลด)
        job = self.store.job(job_id)
        rows = self.store.q("SELECT * FROM rows WHERE job_id=? ORDER BY row_no", (job_id,))
        recs = []
        for r in rows:
            o = json.loads(r["original"] or "{}")
            reasons = "; ".join(REASON_TEXT.get(k, k) for k in json.loads(r["reasons"] or "[]"))
            o.update({
                "ระบบ_หมวด": r["chapter"], "ระบบ_ความมั่นใจหมวด": round(r["chapter_prob"] or 0, 3),
                "ระบบ_รหัส3หลักแนะนำ": r["code3"], "ระบบ_ความน่าจะเป็น": round(r["code3_prob"] or 0, 3),
                "ระบบ_รหัส4หลักแนะนำ": r["code4"], "ระบบ_ชื่อรหัส": r["code4_name"],
                "ระบบ_รหัสจากพจนานุกรม": r["dict_code4"], "ระบบ_สาเหตุพื้นฐานที่อ่านได้": r["underlying"],
                "ระบบ_สถานะ": STATUS_TEXT.get(r["status"], r["status"]), "ระบบ_รหัสสุดท้าย": r["final_code"] or "",
                "ระบบ_ที่มาของรหัสสุดท้าย": {"auto": "อัตโนมัติ", "model": "ยืนยันตามที่แนะนำ", "dictionary": "เลือกจากพจนานุกรม",
                                            "manual": "เลือกเอง"}.get(r["final_source"] or "", r["final_source"] or ""),
                "ระบบ_เหตุผลที่ต้องตรวจ": reasons, "ระบบ_คำถามถึงแพทย์": r["question"] or "",
            })
            recs.append(o)
        df = pd.DataFrame(recs)
        num = re.compile(r"^-?(0|[1-9]\d*)(\.\d+)?$")
        for col in df.columns:                      # คอลัมน์ตัวเลขจากไฟล์เดิมกลับเป็นตัวเลข (รหัสที่ขึ้นต้นด้วย 0 ยังเป็นข้อความ)
            if not str(col).startswith("ระบบ_"):
                v = df[col].astype(str)
                if v.ne("").any() and v[v.ne("")].str.match(num).all():
                    df[col] = pd.to_numeric(df[col].replace("", None), errors="coerce")
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            df.to_excel(xw, index=False, sheet_name="ผลการให้รหัส")
            ws = xw.sheets["ผลการให้รหัส"]
            ws.freeze_panes = "A2"
            from openpyxl.styles import Font, PatternFill
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF" if str(cell.value).startswith("ระบบ_") else "13262F")
                if str(cell.value).startswith("ระบบ_"):
                    cell.fill = PatternFill("solid", fgColor="0E7490")
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in list(col)[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width * 1.1), 60)
            c = self.store.counts(job_id)
            info = pd.DataFrame([
                ("ไฟล์", job["filename"] if job else job_id), ("จำนวนข้อความ", c.get("total", 0)),
                ("ให้รหัสอัตโนมัติ", c.get("auto", 0)), ("ยืนยันแล้ว", c.get("confirmed", 0)),
                ("รอตรวจ", c.get("review", 0)), ("รอข้อมูลแพทย์", c.get("asked", 0)), ("อ่านไม่ได้", c.get("empty", 0)),
                ("เกณฑ์ความมั่นใจหมวด", round(self.pipe.sel["tau_chapter"], 3)),
                ("หมายเหตุ", "รหัสทั้งหมดเป็นคำแนะนำจากระบบ บุคลากรทางการแพทย์เป็นผู้ตัดสินรหัสสุดท้าย"),
                ("ส่งออกเมื่อ", time.strftime("%Y-%m-%d %H:%M")),
            ], columns=["รายการ", "ค่า"])
            info.to_excel(xw, index=False, sheet_name="สรุป")
            xw.sheets["สรุป"].column_dimensions["A"].width = 24
            xw.sheets["สรุป"].column_dimensions["B"].width = 70
        return buf.getvalue()

    @staticmethod
    def new_job_id() -> str:
        return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
