"""CODA v2: เลือกรหัส 3 หลักด้วย ranker จากผู้สมัครหลายแหล่ง แล้วเลือกตัวที่ 4 ภายใต้รหัสนั้น

ใช้ไฟล์ใน models/coda_v2/ (สร้างจาก scripts ใน coda_accuracy_v2):
  w_gold_weights.npz  โมเดล W+gold (weak labels + ชื่อโรคทุกรหัส + gold train/dev)
  w_vec.joblib        TF-IDF ของ W
  coda_v2_rankers.json ต้นไม้ของ LightGBM (ทำนายด้วย numpy ไม่ต้องติดตั้ง lightgbm)
  coda_v2_gold_ref.csv ข้อความ gold train/dev สำหรับหาข้อความคล้าย
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


class Forest:
    """ทำนายด้วยต้นไม้ที่ส่งออกจาก LightGBM (เฉลี่ยหลาย seed)"""
    def __init__(self, bags):
        self.bags = [[{k: np.asarray(v) for k, v in t.items()} for t in trees] for trees in bags]

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        tot = np.zeros(len(X))
        for trees in self.bags:
            s = np.zeros(len(X))
            for t in trees:
                node = np.zeros(len(X), dtype=int)
                while True:
                    f = t["f"][node]
                    inner = f >= 0
                    if not inner.any():
                        break
                    xi = X[np.arange(len(X)), np.where(inner, f, 0)]
                    go_left = np.where(np.isnan(xi), t["l"][node] >= 0, xi <= t["t"][node])
                    node = np.where(inner, np.where(go_left, t["l"][node], t["r"][node]), node)
                s += t["v"][node]
            tot += s
        return tot / len(self.bags)


EXT = re.compile(r"อุบัติเหตุ|รถ|ชน|ตก|ล้ม(?!เหลว)|จมน้ำ|ยิง|แทง|ทำร้าย|ผูกคอ|แขวนคอ|ไฟฟ้า|สารพิษ|ยาฆ่า")
STOP = {"ที่", "และ", "ของ", "ใน", "จาก", "ไม่", "ระบุ", "รายละเอียด", "อื่น", "แบบ", "โรค", "ภาวะ", "การ", "มี", "เป็น", "หรือ", "ซึ่ง", "ด้วย", "ไว้", "ใด"}


class CodaV2:
    def __init__(self, model_dir: Path, pp, dict_df: pd.DataFrame, weak_path: Path, cache_dir: Path, lock):
        import joblib
        import keras
        self.pp, self.lock = pp, lock
        md = Path(model_dir)
        V = joblib.load(md / "w_vec.joblib")
        self.cv, self.wv, self.classes = V["cv"], V["wv"], np.array(V["classes"])
        W = np.load(md / "w_gold_weights.npz")
        w = [W[f"w{i}"].astype(np.float32) for i in range(len(W.files))]
        inp = keras.Input(shape=(w[0].shape[0],), sparse=True)
        h = keras.layers.Dense(w[0].shape[1], activation="relu")(inp)
        out = keras.layers.Dense(w[2].shape[1], activation="softmax")(h)
        self.w_model = keras.Model(inp, out)
        self.w_model.set_weights(w)
        R = json.load(open(md / "coda_v2_rankers.json", encoding="utf-8"))
        self.meta = R
        self.f3, self.f4 = Forest(R["rank3"]), Forest(R["rank4"])
        self.F3, self.F4, self.mech = R["feats3"], R["feats4"], set(R["mech"])
        self.prior4, self.wprior = R["prior4"], R["weak_prior"]
        # พจนานุกรม: ชื่อโรคทุกชื่อ → เวกเตอร์ (ใช้หา sim กับข้อความ)
        d = dict_df[dict_df["name_th"] != ""]
        names = [pp.preprocess(n, do_tokenize=False)["text"] for n in d["name_th"]]
        self.N = self.cv.transform(names).tocsr()
        self.c3_list = sorted(set(d["code3"]))
        self.c3_idx = {c: i for i, c in enumerate(self.c3_list)}
        self.name_rows = np.array([self.c3_idx[c] for c in d["code3"]])
        self.code_ch = dict(zip(dict_df["code3"], dict_df["chapter"]))
        self.code_ch["X59"] = "XX"
        self.kids = {c: g[~g["is_heading"]] for c, g in dict_df.groupby("code3")}
        heads = dict_df[dict_df["is_heading"]].drop_duplicates("code3").set_index("code3")
        tok = lambda s: set(pp.tokenize(pp.clean_text(s))) if s else set()
        self.name_tok = {r.code: tok(r.name_th) for r in dict_df.itertuples()}
        self.head_tok = {c: tok(r.code3_th or r.name_th) for c, r in heads.iterrows()}
        self.kid_vec = {c: self.cv.transform(g["name_th"].map(pp.clean_text)) for c, g in self.kids.items() if len(g)}
        # gold train/dev สำหรับข้อความคล้าย
        g = pd.read_csv(md / "coda_v2_gold_ref.csv", dtype=str, keep_default_na=False)
        self.gold_ref3 = g["ref3"].values
        self.Cg = self.cv.transform(g["underlying"] + " | " + g["clean"]).tocsr()
        # คลัง weak labels สำหรับ kNN (cache)
        self._weak(weak_path, Path(cache_dir))

    def _weak(self, weak_path, cache):
        cache.mkdir(parents=True, exist_ok=True)
        f = cache / "v2_weak_index.npz"
        meta = cache / "v2_weak_index.json"
        sig = f"{Path(weak_path).stat().st_mtime:.0f}"
        if f.exists() and meta.exists() and json.load(open(meta)).get("sig") == sig:
            self.Cw = sp.load_npz(f).tocsr()
            self.wl = np.array(json.load(open(meta))["labels"])
            return
        w = pd.read_parquet(weak_path, columns=["text", "underlying", "weak3"])
        w = w[w["weak3"].fillna("") != ""].drop_duplicates("text")
        self.Cw = self.cv.transform(w["underlying"].fillna("") + " | " + w["text"].fillna("")).tocsr().astype(np.float32)
        self.wl = w["weak3"].values
        sp.save_npz(f, self.Cw)
        json.dump({"sig": sig, "labels": list(self.wl)}, open(meta, "w"))

    # ------------------------------------------------------------------
    def _maxsim(self, Q):
        S = (Q @ self.N.T).tocsr()
        out = np.zeros((Q.shape[0], len(self.c3_list)), dtype=np.float32)
        for i in range(S.shape[0]):
            r = S.getrow(i)
            if r.nnz:
                np.maximum.at(out[i], self.name_rows[r.indices], r.data)
        return out

    def rank(self, P, raw4, ill, k=5):
        """P = ผล preprocess, raw4 = ผลค้นพจนานุกรม 4 หลัก, ill = ความน่าจะเป็นข้อความไม่ชัด → [(code3, score)] ต่อข้อความ"""
        cv = self.cv
        CU = cv.transform([p["underlying"] for p in P]).tocsr()
        CT = cv.transform([p["text"] for p in P]).tocsr()
        CO = cv.transform([" ".join(s["text"] for s in p["segments"] if s["role"] not in ("underlying", "single")) for p in P]).tocsr()
        su, st, so = self._maxsim(CU), self._maxsim(CT), self._maxsim(CO)
        Cq = cv.transform([f"{p['underlying']} | {p['text']}" for p in P]).tocsr().astype(np.float32)
        Xw = sp.hstack([Cq, self.wv.transform([" ".join(p["tokens"]) for p in P])]).tocsr().astype(np.float32)
        with self.lock:
            pw = self.w_model.predict(Xw, batch_size=256, verbose=0)
        SW = (Cq @ self.Cw.T).tocsr()
        SG = (Cq @ self.Cg.T).toarray()
        rows, qid = [], []
        for i, p in enumerate(P):
            o = np.argsort(-pw[i])[:10]
            wr = {self.classes[j]: (r + 1, float(pw[i, j])) for r, j in enumerate(o)}
            b5 = {}
            for code, s in raw4[i]:
                if code[:3] not in b5:
                    b5[code[:3]] = (len(b5) + 1, float(s))
                if len(b5) >= 10:
                    break
            kw = {}
            r = SW.getrow(i)
            if r.nnz:
                top = np.argsort(-r.data)[:20]
                sc = {}
                for j, s in zip(r.indices[top], r.data[top]):
                    sc[self.wl[j]] = sc.get(self.wl[j], 0) + s ** 4
                tot = sum(sc.values()) or 1
                mx = float(r.data[top].max())
                kw = {c: (v / tot, mx) for c, v in sc.items()}
            kg = {}
            for j in np.argsort(-SG[i])[:5]:
                c = self.gold_ref3[j]
                if c not in kg:
                    kg[c] = float(SG[i, j])
            cand = set(wr) | set(b5) | set(kw) | set(kg)
            nseg = float(len(p["segments"]))
            ext = bool(EXT.search(p["text"]))
            feats = []
            for c in cand:
                ci = self.c3_idx.get(c)
                g = lambda M: float(M[i, ci]) if ci is not None else 0.0
                f = {"cand": c, "d1_r": 99, "d1_p": 0, "lr_r": 99, "lr_p": 0,
                     "w_r": wr.get(c, (99, 0))[0], "w_p": wr.get(c, (99, 0))[1], "b5_r": b5.get(c, (99, 0))[0], "b5_s": b5.get(c, (99, 0))[1],
                     "kw": kw.get(c, (0, 0))[0], "kw_sim": kw.get(c, (0, 0))[1], "kg": kg.get(c, 0.0), "ch_p": 0,
                     "prior": float(self.wprior.get(c, 0)), "ill_R": float(ill[i]) * (c[0] == "R"), "ext_VY": float(ext) * (c[0] in "VWXY"),
                     "unk_R99": float(p["is_unknown"]) * (c == "R99"), "sen_R54": float(p["is_senility"]) * (c == "R54"),
                     "is_X59": float(c == "X59"), "is_R": float(c[0] == "R"),
                     "is_mech": float(c in self.mech), "mech_multi": float(c in self.mech) * float(nseg > 1),
                     "sim_diff": g(su) - g(so), "sim_u": g(su), "sim_t": g(st), "sim_o": g(so), "n_seg": nseg}
                f["n_votes"] = sum(x < 99 for x in (f["w_r"], f["b5_r"])) + (f["kw"] > 0) + (f["kg"] > 0)
                feats.append(f)
            order = sorted(-f["sim_u"] for f in feats)
            for f in feats:
                f["sim_u_rank"] = order.index(-f["sim_u"]) + 1
            rows += feats
            qid += [i] * len(feats)
        out = [[] for _ in P]
        if rows:
            X = np.array([[f[n] for n in self.F3] for f in rows], dtype=float)
            s = self.f3.predict(X)
            for f, q, v in zip(rows, qid, s):
                out[q].append((f["cand"], float(v)))
        res = []
        for lst in out:
            lst.sort(key=lambda x: -x[1])
            top = lst[:k]
            if top:   # แปลงคะแนน ranker เป็นสัดส่วน (softmax) ไว้แสดงผล
                e = np.exp(np.array([v for _, v in lst]) - lst[0][1])
                pr = e / e.sum()
                top = [(c, float(pr[j])) for j, (c, _) in enumerate(top)]
            res.append(top)
        return res

    def fourth(self, i_text, p, code3, raw4_i):
        """เลือกรหัสย่อย (ตัวที่ 4) ภายใต้ code3"""
        k = self.kids.get(code3)
        if k is None or len(k) == 0:
            return code3
        raw = {code: (r + 1, s) for r, (code, s) in enumerate(raw4_i)}
        sims = (self.cv.transform([p["text"]]) @ self.kid_vec[code3].T).toarray().ravel()
        toks = set(p["tokens"]) if p.get("tokens") else set(self.pp.tokenize(p["text"]))
        rows = []
        for j, r in enumerate(k.itertuples()):
            dist = self.name_tok.get(r.code, set()) - self.head_tok.get(code3, set()) - STOP
            hit = len(dist & toks)
            rows.append([float(r.code.endswith("9")), float("ไม่ระบุ" in r.name_th), float(r.code.endswith("8")),
                         self.prior4.get(r.code, 0.0), self.prior4.get(code3 + "#", 0.0), float(sims[j]),
                         float((sims > sims[j]).sum() + 1), float(hit), hit / max(len(dist), 1),
                         float(raw.get(r.code, (300, 0))[0]), float(raw.get(r.code, (300, 0))[1]), float(len(k))])
        s = self.f4.predict(np.array(rows))
        return k.iloc[int(np.argmax(s))]["code"]
