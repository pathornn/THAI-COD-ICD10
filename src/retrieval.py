"""retrieval: ค้นหารหัส ICD-10-TM จากข้อความโดยไม่ใช้ label (M4) ใช้ต่อใน M5 (weak label) และแอป (M8)

ส่วนประกอบ
- load_label_space()  รหัสที่ใช้เป็นสาเหตุการตายได้ (ตัดหัวหมวด, แพทย์แผนไทย U50–U99, Z, U อื่นยกเว้น U07)
- build_docs()        เอกสารต่อรหัส: ไทย / อังกฤษ / ไทย+อังกฤษ, เลือกเติมชื่อหมวด 3 หลักและ alias
- TfidfRetriever      TF-IDF char n-gram + cosine
- to_code3()          รวมผลระดับรหัส → อันดับรหัส 3 หลัก (S/T map เป็น X59 ได้ตามกฎ WHO)
- organ_penalty()     ลดคะแนนผู้สมัครที่ไม่มีคำอวัยวะเดียวกับข้อความ (จากข้อค้นพบใน 02)
- recall_at_k(), mrr(), evaluate()
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as l2norm

import config
import preprocess as pp
from build_icd_dict import apply_fixes

ALIASES = config.LEXICON / "icd_aliases.csv"


# ---------------------------------------------------------------------- #
# label space และเอกสาร
# ---------------------------------------------------------------------- #
def load_label_space(include_injury: bool = False) -> pd.DataFrame:
    """รหัส 3–4 หลักที่ลงเป็นสาเหตุการตายได้ include_injury=True เก็บ S/T ไว้ (ใช้คู่กับ to_code3(map_injury=True))"""
    d = pd.read_csv(config.DICT_4CHAR, dtype=str, keep_default_na=False)
    d = apply_fixes(d)
    d = d[d["is_heading"].astype(str) != "True"]
    keep = ~d["code"].str.match(r"U(?!07)|Z")
    if not include_injury:
        keep &= ~d["code"].str[0].isin(["S", "T"])
    d = d[keep].copy()
    d["name_th"] = d["name_th"].str.replace(r"^[A-Za-z]\d+(?:\.\d+)?-", "", regex=True)
    return d.reset_index(drop=True)


def load_aliases() -> pd.DataFrame:
    return pd.read_csv(ALIASES, dtype=str).fillna("") if ALIASES.exists() else pd.DataFrame(columns=["code", "alias"])


def light(t: str) -> str:
    """normalize เบา: clean_text อย่างเดียว (ใช้กับ baseline ที่ไม่ preprocess)"""
    return pp.clean_text(t)


def full(t: str) -> str:
    return pp.normalize_medical(pp.clean_text(t))


def dict_side(t: str) -> str:
    """แปลงเป็นภาษาพจนานุกรม: แก้คำผิด → ตัดวลีมาตรฐาน/คำบอกความรุนแรง → คำพ้อง (คงช่องว่าง)"""
    t = pp.DICT_BOILER.sub(" ", full(t))
    t = pp.SEVERITY.sub(" ", pp.MULTI_SPACE.sub(" ", t).strip())
    return pp.to_dict_terms(pp.MULTI_SPACE.sub(" ", t).strip())


def build_docs(ls: pd.DataFrame, lang: str = "th", norm=light, with_code3: bool = True,
               aliases: pd.DataFrame | None = None, multi: bool = False) -> pd.Series:
    """เอกสารต่อรหัส (index = code) lang: th | en | th_en
    multi=True: แยกชื่อ / ชื่อหมวด / alias แต่ละอันเป็นเอกสารของตัวเอง (index ซ้ำได้) แล้วใช้คะแนนสูงสุดต่อรหัส
    ช่วยให้ alias สั้นๆ ไม่ถูกเจือจางด้วยชื่อทางการที่ยาว"""
    if multi and lang == "th":
        rows = [(c, n) for c, n in zip(ls["code"], ls["name_th"])]
        if with_code3:
            rows += [(c, n) for c, n in zip(ls["code"], ls["code3_th"])]
        if aliases is not None and len(aliases):
            ok = set(ls["code"])
            rows += [(c, a) for c, a in zip(aliases["code"], aliases["alias"]) if c in ok]
        doc = pd.Series([r[1] for r in rows], index=[r[0] for r in rows]).map(norm)
        doc = doc[doc.str.strip() != ""]
        keep = ~pd.Series(list(zip(doc.index, doc.values))).duplicated().values
        return doc[keep]
    parts = []
    if lang in ("th", "th_en"):
        th = ls["name_th"] + (" " + ls["code3_th"] if with_code3 else "")
        parts.append(th)
    if lang in ("en", "th_en"):
        en = ls["name_en"] + (" " + ls["code3_en"] if with_code3 else "")
        parts.append(en.str.lower())
    doc = parts[0] if len(parts) == 1 else parts[0] + " " + parts[1]
    doc = pd.Series(doc.values, index=ls["code"].values)
    if aliases is not None and len(aliases):
        extra = aliases[aliases["code"].isin(doc.index)].groupby("code")["alias"].apply(" ".join)
        doc.loc[extra.index] = doc.loc[extra.index] + " " + extra
    doc = doc.map(norm)
    return doc[doc.str.strip() != ""]


# ---------------------------------------------------------------------- #
# TF-IDF retriever
# ---------------------------------------------------------------------- #
class TfidfRetriever:
    def __init__(self, ngram_range=(2, 4), analyzer="char_wb", **kw):
        self.vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, sublinear_tf=True, min_df=1, **kw)

    def fit(self, docs: pd.Series):
        self.codes = np.asarray(docs.index)
        self.D = self.vec.fit_transform(docs.values)
        return self

    def scores(self, queries) -> np.ndarray:
        Q = self.vec.transform(list(queries))
        return (Q @ self.D.T).toarray()

    def search(self, queries, k: int = 20, batch: int = 2000) -> list[list[tuple[str, float]]]:
        queries, out = list(queries), []
        for i in range(0, len(queries), batch):        # ทีละชุด กันหน่วยความจำ (คะแนนเป็น matrix หนาแน่น)
            out += topk(self.scores(queries[i:i + batch]).astype(np.float32), self.codes, k)
        return out


def topk(S: np.ndarray, codes, k: int = 20):
    codes = np.asarray(codes)
    k = min(k, S.shape[1])
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    out = []
    for i, row in enumerate(idx):
        row = row[np.argsort(-S[i, row])]
        out.append([(codes[j], float(S[i, j])) for j in row])
    return out


def dense_search(Q: np.ndarray, D: np.ndarray, codes, k: int = 20):
    Q, D = l2norm(Q), l2norm(D)
    return topk(Q @ D.T, codes, k)


# ---------------------------------------------------------------------- #
# รวมเป็นรหัส 3 หลัก และกฎช่วย
# ---------------------------------------------------------------------- #
def to_code3(results, map_injury: bool = False, k: int = 10):
    """แปลงรายการ (code, score) เป็นรายการรหัส 3 หลักไม่ซ้ำ เรียงตามคะแนนสูงสุดของรหัสลูก
    map_injury: ผู้สมัคร S/T (บาดเจ็บ) แปลงเป็น X59 เพราะสาเหตุพื้นฐานของการบาดเจ็บต้องเป็นสาเหตุภายนอก"""
    out = []
    for res in results:
        seen, row = set(), []
        for code, sc in res:
            c3 = code[:3]
            if map_injury and c3[0] in "ST":
                c3 = "X59"
            if c3 not in seen:
                seen.add(c3)
                row.append(c3)
            if len(row) >= k:
                break
        out.append(row)
    return out


ORGANS = ["ปอด", "หัวใจ", "ตับ", "ไต", "สมอง", "กระเพาะ", "ลำไส้", "เต้านม", "มดลูก", "รังไข่", "ต่อมลูกหมาก", "ตับอ่อน",
          "หลอดอาหาร", "ถุงน้ำดี", "ท่อน้ำดี", "กระดูก", "ผิวหนัง", "ปาก", "ตา", "หู", "จมูก", "คอ", "เลือด", "ต่อมไทรอยด์",
          "กล่องเสียง", "กระเพาะปัสสาวะ", "ไขกระดูก"]
_ORG = re.compile("|".join(sorted(ORGANS, key=len, reverse=True)))


def organs(t: str) -> set[str]:
    return set(_ORG.findall(t))


def organ_penalty(queries, results, docs: pd.Series, penalty: float = 0.5):
    """คูณคะแนนด้วย penalty ถ้าข้อความระบุอวัยวะ แต่เอกสารของผู้สมัครไม่มีอวัยวะนั้นเลย แล้วเรียงใหม่"""
    doc_org = {}
    for c, d in docs.items():
        doc_org.setdefault(c, set()).update(organs(d))
    out = []
    for q, res in zip(queries, results):
        qo = organs(q)
        if not qo:
            out.append(res)
            continue
        new = [(c, s * (1.0 if qo & doc_org.get(c, set()) else penalty)) for c, s in res]
        out.append(sorted(new, key=lambda x: -x[1]))
    return out


# ---------------------------------------------------------------------- #
# วัดผล
# ---------------------------------------------------------------------- #
def recall_at_k(gold, ranked, k: int) -> float:
    return float(np.mean([g in r[:k] for g, r in zip(gold, ranked)]))


def mrr(gold, ranked, k: int = 10) -> float:
    return float(np.mean([1.0 / (r[:k].index(g) + 1) if g in r[:k] else 0.0 for g, r in zip(gold, ranked)]))


def evaluate(gold3, ranked3, gold_ch=None, code2ch=None) -> dict:
    m = {f"R@{k}": recall_at_k(gold3, ranked3, k) for k in (1, 5, 10)}
    m["MRR"] = mrr(gold3, ranked3)
    m["coverage"] = float(np.mean([len(r) > 0 for r in ranked3]))
    if gold_ch is not None and code2ch is not None:
        from sklearn.metrics import f1_score
        pred = [code2ch.get(r[0], "none") if r else "none" for r in ranked3]
        m["chapter_acc"] = float(np.mean([p == g for p, g in zip(pred, gold_ch)]))
        m["chapter_macroF1"] = float(f1_score(list(gold_ch), pred, average="macro", labels=sorted(set(gold_ch))))
    return m


# ---------------------------------------------------------------------- #
# กฎการให้รหัส (B5) และตัวค้นหาสำเร็จรูป
# ---------------------------------------------------------------------- #
EXTERNAL = re.compile(r"อุบัติเหตุ|จราจร|รถ|ชน|(?<!แ)ตก|ล้ม(?!เหลว)|จมน้ำ|ไฟฟ้า|ยิง|กระสุน|แทง|ทำร้าย|ผูกคอ|แขวนคอ|ฆ่าตัวตาย|สารพิษ|ยาฆ่า"
                      r"|ถูก|สำลัก|ของแข็ง|ไฟไหม้|ระเบิด|งูกัด|สุนัขกัด|ทับ")
PERINATAL = re.compile(r"ทารก|คลอด|แรกเกิด|ครรภ์|มารดา|ตั้งครรภ์|แท้ง|กำเนิด")


def coding_rules(texts, results, poq_penalty: float = 0.6, ext_boost: float = 1.3):
    """กฎจาก WHO / แนวทางให้รหัส: (1) ข้อความมีคำบอกสาเหตุภายนอก → ให้น้ำหนักรหัส V–Y
    (2) ไม่มีคำเกี่ยวกับการตั้งครรภ์/ทารก/แต่กำเนิด → ลดน้ำหนักหมวด O, P, Q"""
    out = []
    for t, res in zip(texts, results):
        ext, peri = bool(EXTERNAL.search(t)), bool(PERINATAL.search(t))
        new = [(c, s * (poq_penalty if (c[0] in "OPQ" and not peri) else 1.0) * (ext_boost if (ext and c[0] in "VWXY") else 1.0))
               for c, s in res]
        out.append(sorted(new, key=lambda x: -x[1]))
    return out


class IcdRetriever:
    """B5 สำเร็จรูป: TF-IDF char บนเอกสารภาษาพจนานุกรม + alias + organ penalty + กฎการให้รหัส + S/T → X59
    ใช้: r = IcdRetriever().fit(); r.search(["ตับแตกจากอุบัติเหตุจราจร"])"""

    def __init__(self, organ_pen: float = 0.5, poq_penalty: float = 0.6, ext_boost: float = 1.3, k: int = 100):
        self.organ_pen, self.poq_penalty, self.ext_boost, self.k = organ_pen, poq_penalty, ext_boost, k

    def fit(self, ls: pd.DataFrame | None = None, aliases: pd.DataFrame | None = None):
        ls = load_label_space(include_injury=True) if ls is None else ls
        aliases = load_aliases() if aliases is None else aliases
        self.docs = build_docs(ls, "th", dict_side, aliases=aliases, multi=True)
        self.tfidf = TfidfRetriever().fit(self.docs)
        self.names = dict(zip(ls["code"], ls["name_th"].where(ls["name_th"] != "", ls["code3_th"])))
        return self

    def search_prepared(self, underlying: list[str], text: list[str], k3: int = 10):
        q = [dict_side(u) for u in underlying]
        res = self.tfidf.search(q, self.k)
        res = organ_penalty(q, res, self.docs, self.organ_pen)
        res = coding_rules(text, res, self.poq_penalty, self.ext_boost)
        return to_code3(res, map_injury=True, k=k3), res

    def search(self, raw_texts: list[str], k3: int = 10):
        P = [pp.preprocess(t, do_tokenize=False) for t in raw_texts]
        return self.search_prepared([p["underlying"] for p in P], [p["text"] for p in P], k3)[0]
