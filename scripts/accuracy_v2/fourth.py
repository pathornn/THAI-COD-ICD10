"""เลือกตัวที่ 4: ให้รหัส 3 หลักแล้ว จัดอันดับรหัสย่อยด้วย LightGBM (prior จาก gold, ความคล้ายกับชื่อรหัสย่อย, ผลค้นพจนานุกรม, .9)"""
from _paths import DRIVE, REPO  # ตั้ง path และย้ายไปทำงานในโฟลเดอร์ผลลัพธ์
import sys, pickle, re, numpy as np, pandas as pd, joblib, lightgbm as lgb
from sklearn.model_selection import KFold
import preprocess as pp
G = pd.read_pickle("gold_all.pkl").reset_index(drop=True)
M = pickle.load(open("meta.pkl", "rb"))
ok = (G.uncodable.astype(str).str.lower() != "true").values
d = pd.read_csv(DRIVE + "/data/dictionary/icd10tm_th_en_4char.csv", dtype=str, keep_default_na=False)
d["is_heading"] = d.is_heading.str.lower() == "true"
kids = {c: g[~g.is_heading] for c, g in d.groupby("code3")}
head = d[d.is_heading].drop_duplicates("code3").set_index("code3")
tok = lambda s: set(pp.tokenize(pp.clean_text(s))) if s else set()
name_tok = {r.code: tok(r.name_th) for r in d.itertuples()}
head_tok = {c: tok(r.code3_th or r.name_th) for c, r in head.iterrows()}
cv = joblib.load("w_vec.joblib")["cv"]
GT = [set(t.split()) for t in G.tokens]
GV = cv.transform(G.clean.fillna(""))
STOP = {"ที่", "และ", "ของ", "ใน", "จาก", "ไม่", "ระบุ", "รายละเอียด", "อื่น", "แบบ", "โรค", "ภาวะ", "การ", "มี", "เป็น", "หรือ", "ซึ่ง", "ด้วย", "ไว้", "ใด"}
def child_rows(i, c3, prior):
    k = kids.get(c3)
    if k is None or len(k) == 0:
        return [{"cand": c3, "only": 1.0}]
    raw = {code: (r + 1, s) for r, (code, s) in enumerate(M["raw4"][i])}
    V = cv.transform(k.name_th.map(lambda s: pp.clean_text(s)))
    sims = (GV[i] @ V.T).toarray().ravel()
    out = []
    for j, r in enumerate(k.itertuples()):
        dist = name_tok.get(r.code, set()) - head_tok.get(c3, set()) - STOP
        hit = len(dist & GT[i])
        out.append({"cand": r.code, "only": 0.0, "is9": float(r.code.endswith("9")), "unspec": float("ไม่ระบุ" in r.name_th),
                    "is8": float(r.code.endswith("8")), "prior": prior.get(r.code, 0.0), "prior_n": prior.get(c3 + "#", 0.0),
                    "sim": float(sims[j]), "sim_rank": float((sims > sims[j]).sum() + 1), "dist_hit": float(hit),
                    "dist_frac": hit / max(len(dist), 1), "b5_r": float(raw.get(r.code, (300, 0))[0]), "b5_s": float(raw.get(r.code, (300, 0))[1]),
                    "n_kids": float(len(k))})
    return out
FEATS = ["is9", "unspec", "is8", "prior", "prior_n", "sim", "sim_rank", "dist_hit", "dist_frac", "b5_r", "b5_s", "n_kids"]
def priors(idx):
    p = {}; n = {}
    for i in idx:
        r4 = G.ref4[i]
        if len(r4) == 4:
            p[r4] = p.get(r4, 0) + 1; n[r4[:3]] = n.get(r4[:3], 0) + 1
    out = {k: v / n[k[:3]] for k, v in p.items()}
    out.update({k + "#": float(v) for k, v in n.items()})
    return out
def frame(idx, prior, code3_of):
    R = []
    for i in idx:
        for r in child_rows(i, code3_of(i), prior):
            r["qid"] = i; r["y"] = int(r["cand"] == G.ref4[i]); R.append(r)
    return pd.DataFrame(R).fillna(0)
def fit(df):
    df = df[df.only == 0].sort_values("qid")
    g = df.groupby("qid", sort=False).size().values
    ms = [lgb.LGBMRanker(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=10, subsample=0.8, subsample_freq=1, random_state=s, verbose=-1).fit(df[FEATS], df.y, group=g) for s in (0, 1, 2)]
    return ms
def choose(ms, df):
    df = df.copy()
    df["s"] = np.mean([m.predict(df[FEATS]) for m in ms], axis=0) if ms else 0
    df.loc[df.only == 1, "s"] = 1
    return df.sort_values(["qid", "s"], ascending=[True, False]).groupby("qid").head(1).set_index("qid").cand
def default9(c3):
    k = kids.get(c3)
    if k is None or len(k) == 0: return c3
    k9 = k[k.code.str.endswith("9")]
    return (k9 if len(k9) else k).iloc[0].code
if __name__ == "__main__":
    trdev = np.where(G.split.isin(["train", "dev"]).values & ok)[0]
    preds = {}
    for a, b in KFold(5, shuffle=True, random_state=0).split(trdev):
        tr, te = trdev[a], trdev[b]; pr = priors(tr)
        ms = fit(frame(tr, pr, lambda i: G.ref3[i]))
        preds.update(choose(ms, frame(te, pr, lambda i: G.ref3[i])).to_dict())
    ref4 = G.ref4.values
    acc = np.mean([preds[i] == ref4[i] for i in trdev]); acc9 = np.mean([default9(G.ref3[i]) == ref4[i] for i in trdev])
    print(f"4th char given correct code3 (CV train+dev, n={len(trdev)}): ranker {acc:.3f} | .9 default {acc9:.3f}")
    for s in ["train", "dev"]:
        ii = [i for i in trdev if G.split[i] == s]
        print(f"   {s}: ranker {np.mean([preds[i] == ref4[i] for i in ii]):.3f} | .9 {np.mean([default9(G.ref3[i]) == ref4[i] for i in ii]):.3f}")
    pickle.dump(preds, open("fourth_cv.pkl", "wb"))
