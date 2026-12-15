"""predict: ระบบให้รหัสฉบับสุดท้าย (M8) ใช้ทั้งในแอป Streamlit และ 08_evaluation_app

ข้อความดิบ → preprocess (M1) → D1 (06) ทาย chapter + รหัส 3 หลัก → ตัวตรวจ ill-defined (8.1)
→ ธง "ต้องให้คนตรวจ" จาก threshold ความมั่นใจ (8.3) · B5 (04) ให้รหัส 4 หลักที่ใกล้ที่สุดเป็นตัวเสริม
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

import config
import preprocess as pp

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

FILLER = re.compile(r"โรค|ภาวะ|สภาวะ|อาการ|และ|ร่วมกับ|ร่วม|จาก|เนื่องจาก|เฉียบพลัน|เรื้อรัง|รุนแรง|อย่าง|ทำให้|เสียชีวิต|ตาย|ระบบ|[\s,./()\-]")


def mechanism_only(p: dict) -> bool:
    """ข้อความมีแต่กลไกการตาย (หัวใจหยุดเต้น, หายใจล้มเหลว, ...) ไม่มีโรคอื่น"""
    if not p["has_mechanism"]:
        return False
    rest = FILLER.sub("", pp.MECHANISM.sub("", p["text"]))
    return len(pp.THAI.findall(rest)) < 3


def illdef_rule(p: dict) -> bool:
    """กฎ keyword (ตัวเทียบของ 8.1): กลไกการตายอย่างเดียว / ไม่ทราบสาเหตุ / ชราภาพ / ข้อความว่าง"""
    return bool(mechanism_only(p) or p["is_unknown"] or p["is_senility"] or p["is_empty"])


def illdef_flags(p: dict) -> list[float]:
    return [float(mechanism_only(p)), float(p["has_mechanism"]), float(p["is_unknown"]), float(p["is_senility"]),
            float(p["is_hedged"]), float(p["is_empty"]), float(p["n_segments"] <= 1), min(len(p["text"]), 60) / 60]


def d1_text(p: dict) -> tuple[str, str]:
    """input ของ D1 (เหมือน 06): ข้อความ char = "underlying | text", ข้อความ word = tokens คั่นด้วยช่องว่าง"""
    toks = p["tokens"] if isinstance(p["tokens"], str) else " ".join(p["tokens"])
    return f"{p['underlying']} | {p['text']}", toks


class CodingPipeline:
    def __init__(self, models_dir: Path | None = None, attention: bool = True, explain_lr: bool = True, spell: bool = True):
        import keras
        self.keras = keras
        M = Path(models_dir or config.MODELS)
        self.M = M
        self.icd = joblib.load(M / "tfidf_retriever.joblib"); self.icd.k = 100
        tf_ = joblib.load(M / "d1_tfidf.joblib")
        self.cv, self.wv = tf_["char_vec"], tf_["word_vec"]
        self.d1 = keras.models.load_model(M / "d1.keras")
        self.chapters = json.load(open(M / "d_meta.json"))["chapters"]
        self.d1c3 = keras.models.load_model(M / "d1_code3.keras")
        self.codes = json.load(open(M / "d1_code3_meta.json"))["codes"]
        ill = M / "illdef.joblib"
        self.ill = joblib.load(ill) if ill.exists() else None
        sel = M / "selective.json"
        self.sel = json.load(open(sel)) if sel.exists() else {"tau_chapter": 1.01, "tau_code3": 1.01}
        self.att = None
        if attention and (M / "s4_attention.keras").exists():
            import layers  # noqa: F401  (ลงทะเบียน AttentionPooling)
            self.att = keras.models.load_model(M / "s4_attention.keras")
            self.att_maxlen = json.load(open(M / "s_meta.json"))["maxlen"]
        self.lr = joblib.load(M / "lr_tfidf.joblib") if explain_lr and (M / "lr_tfidf.joblib").exists() else None
        d4 = pd.read_csv(config.DICT_4CHAR, dtype=str, keep_default_na=False)
        self.name4 = dict(zip(d4["code"], d4["name_th"].where(d4["name_th"] != "", d4["name_en"])))
        self.name3 = dict(zip(d4["code3"], d4["code3_th"].where(d4["code3_th"] != "", d4["code3_en"])))
        self.name3["X59"] = "การสัมผัสปัจจัยที่ไม่ระบุรายละเอียด (การบาดเจ็บไม่ทราบสาเหตุ)"
        self.ch_title = dict(zip(d4["chapter"], d4["chapter_title"]))
        self._spell = None
        self._spell_on = spell

    # ------------------------------------------------------------------ #
    def features(self, P: list[dict]):
        ch, wd = zip(*[d1_text(p) for p in P]) if P else ([], [])
        return sp.hstack([self.cv.transform(list(ch)), self.wv.transform(list(wd))]).tocsr()

    def illdef_proba(self, P: list[dict]) -> np.ndarray:
        if self.ill is None:
            return np.array([float(illdef_rule(p)) for p in P])
        F = sp.csr_matrix(np.array([illdef_flags(p) for p in P]))
        X = sp.hstack([self.ill["vec"].transform([p["text"] for p in P]), F]).tocsr() if self.ill.get("use_text", True) else F
        return self.ill["clf"].predict_proba(X)[:, 1]

    def predict(self, texts: list[str], k: int = 5) -> list[dict]:
        P = [pp.preprocess(t) for t in texts]
        X = self.features(P)
        pch = self.d1.predict(X, batch_size=1024, verbose=0)
        p3 = self.d1c3.predict(X, batch_size=1024, verbose=0)
        b5, raw4 = self.icd.search_prepared([p["underlying"] for p in P], [p["text"] for p in P], k3=k)
        ill = self.illdef_proba(P)
        out = []
        for i, p in enumerate(P):
            j = int(pch[i].argmax()); ch, chp = self.chapters[j], float(pch[i, j])
            top = np.argsort(-p3[i])[:k]
            top5 = [{"code3": self.codes[t], "name": self.name3.get(self.codes[t], ""), "prob": float(p3[i, t])} for t in top]
            ill_flag = bool(ill[i] >= (self.ill["thr"] if self.ill else 0.5))
            auto = chp >= self.sel["tau_chapter"] and not ill_flag and not p["is_empty"]
            out.append({
                "text": texts[i], "clean": p["text"], "underlying": p["underlying"], "segments": p["segments"],
                "chapter": ch, "chapter_title": self.ch_title.get(ch, ""), "chapter_prob": chp,
                "top": top5, "code3": top5[0]["code3"], "code3_prob": top5[0]["prob"],
                "code3_auto": top5[0]["prob"] >= self.sel["tau_code3"] and not ill_flag,
                "b5": [{"code3": c, "name": self.name3.get(c, "")} for c in b5[i]],
                "b5_code4": self._dedup(raw4[i], k),
                "ill_defined_prob": float(ill[i]), "ill_defined": ill_flag,
                "auto": bool(auto), "needs_review": not auto, "embedded_code": p["embedded_code"],
                "tokens": p["tokens"],
            })
        return out

    def _dedup(self, res, k):
        seen, out = set(), []
        for c, s in res:                                   # รหัสเดียวกันมีหลายเอกสาร (ชื่อไทย / คำพ้อง) → เก็บคะแนนสูงสุด
            if c not in seen:
                seen.add(c); out.append({"code": c, "name": self.name4.get(c, ""), "score": float(s)})
            if len(out) == k:
                break
        return out

    def predict_df(self, texts: list[str]) -> pd.DataFrame:
        R = self.predict(texts)
        return pd.DataFrame([{
            "text": r["text"], "underlying": r["underlying"], "chapter": r["chapter"], "chapter_prob": round(r["chapter_prob"], 3),
            "code3_top1": r["code3"], "code3_prob": round(r["code3_prob"], 3), "code3_name": r["top"][0]["name"],
            "code3_top5": " ".join(t["code3"] for t in r["top"]), "b5_code4_top3": " ".join(c["code"] for c in r["b5_code4"][:3]),
            "ill_defined": r["ill_defined"], "needs_review": r["needs_review"]} for r in R])

    # ------------------------------------------------------------------ #
    def attention(self, text: str) -> list[tuple[str, float]]:
        """น้ำหนัก attention ของ S4 (07) ต่อโทเคน"""
        if self.att is None:
            return []
        import tensorflow as tf
        p = pp.preprocess(text)
        toks = p["tokens"][: self.att_maxlen]
        a = self.att.predict(tf.constant([" ".join(p["tokens"])]), verbose=0)[0]
        return list(zip(toks, a[: len(toks)].tolist()))

    def lr_contrib(self, text: str, code3: str, top: int = 8) -> list[tuple[str, float]]:
        """feature ที่ดันรหัสนี้ขึ้นมากที่สุดใน Logistic Regression E4 (05): น้ำหนัก × ค่า TF-IDF"""
        if self.lr is None or code3 not in set(self.lr["clf"].classes_):
            return []
        p = pp.preprocess(text)
        xc = self.lr["char_vec"].transform([f"{p['underlying']} | {p['text']}"])
        xw = self.lr["word_vec"].transform([" ".join(p["tokens"])])
        X = sp.hstack([xc, xw]).tocsr()
        names = np.r_[self.lr["char_vec"].get_feature_names_out(), self.lr["word_vec"].get_feature_names_out()]
        row = list(self.lr["clf"].classes_).index(code3)
        coef = self.lr["clf"].coef_[row]
        c = X.multiply(coef).tocsr()
        idx = c.indices[np.argsort(-c.data)][:top]
        n_char = len(self.lr["char_vec"].get_feature_names_out())
        return [(("ตัวอักษร: " if i < n_char else "คำ: ") + names[i].strip(), float(c[0, i])) for i in idx if c[0, i] > 0]

    # ------------------------------------------------------------------ #
    @property
    def spell(self):
        if self._spell is None and self._spell_on and (self.M / "word_lm.pkl").exists():
            from pythainlp.corpus import thai_words
            from ngram_lm import NgramLM
            from spell_lm import SpellCorrector, THAI
            lm = NgramLM.load(self.M / "word_lm.pkl")
            d4 = pd.read_csv(config.DICT_4CHAR, dtype=str, keep_default_na=False)
            vocab = set()
            for s in set(d4["code3_th"]) | set(d4["name_th"]):
                if s:
                    vocab.update(pp.tokenize(pp.normalize_medical(pp.clean_text(s))))
            legit = set(thai_words()) | set(pp.load_lexicon()["medical_words"]) | vocab
            cand = {w: c for w, c in lm.word_count.items() if c >= 5 and w in legit and THAI.search(w) and len(w) >= 2}
            self._spell = (SpellCorrector(lm=lm, candidates=cand, legit=legit), lm)
        return self._spell

    def search_dictionary(self, query: str, k: int = 10) -> pd.DataFrame:
        _, raw = self.icd.search_prepared([pp.preprocess(query, do_tokenize=False)["underlying"]], [query], k3=k)
        return pd.DataFrame([{"รหัส": d["code"], "ชื่อ": d["name"], "คะแนน": round(d["score"], 3)} for d in self._dedup(raw[0], k)])
