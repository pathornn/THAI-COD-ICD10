from _paths import DRIVE, REPO  # ตั้ง path และย้ายไปทำงานในโฟลเดอร์ผลลัพธ์
import pickle, json, sys, numpy as np, pandas as pd, joblib, lightgbm as lgb
from sklearn.model_selection import KFold
G = pd.read_pickle("gold_all.pkl").reset_index(drop=True)
Z = np.load("probs.npz"); M = pickle.load(open("meta.pkl", "rb")); B = pickle.load(open("base_w.pkl", "rb"))
codes = np.array(M["codes"]); lrc = np.array(M["lr_classes"]); wcl = B["w_classes"]; chs = M["chapters"]
p3, plr, pch, ill, pw = Z["p3"], Z["plr"], Z["pch"], Z["ill"], B["pw"]
import os
if os.environ.get("USE_WGOLD") == "1":   # W+gold แบบ out-of-fold (stacking มาตรฐาน)
    from sklearn.model_selection import KFold as _KF
    _G = pd.read_pickle("gold_all.pkl").reset_index(drop=True)
    _ok = (_G.uncodable.astype(str).str.lower() != "true").values
    _trdev = np.where(_G.split.isin(["train", "dev"]).values & _ok)[0]
    pw = np.load("pwg_all.npy").astype(np.float32)
    for k, (_a, _b) in enumerate(_KF(5, shuffle=True, random_state=0).split(_trdev)):
        pw[_trdev[_b]] = np.load(f"pwg_{k}.npy")[_trdev[_b]].astype(np.float32)
    print("using W+gold OOF features")
d = pd.read_csv(DRIVE + "/data/dictionary/icd10tm_th_en_4char.csv", dtype=str, keep_default_na=False)
code_ch = dict(zip(d.code3, d.chapter)); code_ch["X59"] = "XX"
wprior = pd.read_parquet(DRIVE + "/data/weak/weak_labels.parquet", columns=["weak3"]).weak3.value_counts()
wprior = np.log1p(wprior)
V = joblib.load("w_vec.joblib")
C = V["cv"].transform(G.underlying.fillna("") + " | " + G.clean.fillna("")).tocsr()
SG = (C @ C.T).toarray(); np.fill_diagonal(SG, 0)
flags = [json.loads(f) for f in G["flags"]]
DS = pickle.load(open("dict_sims.pkl", "rb")); DSI = {c: i for i, c in enumerate(DS["c3_list"])}
def dsim(key, i, c):
    j = DSI.get(c); return float(DS[key][i, j]) if j is not None else 0.0
ok = (G.uncodable.astype(str).str.lower() != "true").values
EXT = G.clean.str.contains("อุบัติเหตุ|รถ|ชน|ตก|ล้ม(?!เหลว)|จมน้ำ|ยิง|แทง|ทำร้าย|ผูกคอ|แขวนคอ|ไฟฟ้า|สารพิษ|ยาฆ่า", regex=True).values
def rank_of(probs, cls, k=10):
    o = np.argsort(-probs)[:k]; return {cls[j]: (r + 1, float(probs[j])) for r, j in enumerate(o)}
def b5_of(i, k=10):
    out = {}
    for code, s in M["raw4"][i]:
        c3 = code[:3]
        if c3 not in out: out[c3] = (len(out) + 1, float(s))
        if len(out) >= k: break
    return out
def gold_knn(i, pool, k=5):
    if len(pool) == 0: return {}
    s = SG[i, pool]; o = np.argsort(-s)[:k]; out = {}
    for j in o:
        c = G.ref3.values[pool[j]]
        if c not in out: out[c] = float(s[j])
    return out
MECH = {"J96", "I46", "R57", "R09", "R96", "R98", "R99", "R68", "R06", "R40", "I49", "R00", "R55", "J80", "N19", "N17", "K72", "R65"}
FEATS = ["is_mech", "mech_multi", "sim_diff", "sim_u", "sim_t", "sim_o", "sim_u_rank", "n_seg", "d1_r", "d1_p", "lr_r", "lr_p", "w_r", "w_p", "b5_r", "b5_s", "kw", "kw_sim", "kg", "ch_p", "prior", "ill_R", "ext_VY", "unk_R99", "sen_R54", "n_votes", "is_X59", "is_R"]
def rows_for(i, pool, use_d1lr=True):
    d1 = rank_of(p3[i], codes); lr = rank_of(plr[i], lrc); w = rank_of(pw[i], wcl); b5 = b5_of(i)
    kw = B["knn"][i]; kg = gold_knn(i, pool)
    cand = set(w) | set(b5) | set(kw) | set(kg) | ((set(d1) | set(lr)) if use_d1lr else set())
    chp = dict(zip(chs, pch[i])); f = flags[i]; out = []
    for c in cand:
        ch = code_ch.get(c, "")
        r = {"cand": c,
             "d1_r": d1.get(c, (99, 0))[0] if use_d1lr else 99, "d1_p": d1.get(c, (99, 0))[1] if use_d1lr else 0,
             "lr_r": lr.get(c, (99, 0))[0] if use_d1lr else 99, "lr_p": lr.get(c, (99, 0))[1] if use_d1lr else 0,
             "w_r": w.get(c, (99, 0))[0], "w_p": w.get(c, (99, 0))[1], "b5_r": b5.get(c, (99, 0))[0], "b5_s": b5.get(c, (99, 0))[1],
             "kw": kw.get(c, (0, 0))[0], "kw_sim": kw.get(c, (0, 0))[1], "kg": kg.get(c, 0.0),
             "ch_p": float(chp.get(ch, 0)) if use_d1lr else 0, "prior": float(wprior.get(c, 0)),
             "ill_R": float(ill[i]) * (c[0] == "R"), "ext_VY": float(EXT[i]) * (c[0] in "VWXY"),
             "unk_R99": float(f["is_unknown"]) * (c == "R99"), "sen_R54": float(f["is_senility"]) * (c == "R54"),
             "is_X59": float(c == "X59"), "is_R": float(c[0] == "R"),
             "is_mech": float(c in MECH), "mech_multi": float(c in MECH) * float(DS["n_seg"][i] > 1),
             "sim_diff": dsim("sim_u", i, c) - dsim("sim_o", i, c),
             "sim_u": dsim("sim_u", i, c), "sim_t": dsim("sim_t", i, c), "sim_o": dsim("sim_o", i, c), "n_seg": float(DS["n_seg"][i])}
        r["n_votes"] = sum(x < 99 for x in (r["d1_r"], r["lr_r"], r["w_r"], r["b5_r"])) + (r["kw"] > 0) + (r["kg"] > 0)
        out.append(r)
    su = sorted((-r["sim_u"] for r in out))
    for r in out: r["sim_u_rank"] = su.index(-r["sim_u"]) + 1
    return out
def build(idx, pool_fn, use_d1lr):
    R, grp, y = [], [], []
    for i in idx:
        rs = rows_for(i, pool_fn(i), use_d1lr)
        for r in rs: r["qid"] = i; r["y"] = int(r["cand"] == G.ref3.values[i])
        R += rs
    return pd.DataFrame(R)
class Bag:
    def __init__(self, ms): self.ms = ms
    def predict(self, X): return np.mean([m.predict(X) for m in self.ms], axis=0)
def fit(df, seeds=(0, 1, 2)):
    df = df.sort_values("qid")
    g = df.groupby("qid", sort=False).size().values
    ms = []
    for sd in seeds:
        m = lgb.LGBMRanker(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, random_state=sd, verbose=-1)
        m.fit(df[FEATS], df["y"], group=g); ms.append(m)
    return Bag(ms)
def predict(m, df):
    df = df.copy(); df["s"] = m.predict(df[FEATS])
    return df.sort_values(["qid", "s"], ascending=[True, False]).groupby("qid").head(5).groupby("qid")["cand"].apply(list)
def cv_eval(train_idx, use_d1lr, label):
    kf = KFold(5, shuffle=True, random_state=0); preds = {}; recall = []
    for a, b in kf.split(train_idx):
        tr, te = train_idx[a], train_idx[b]
        dtr = build(tr, lambda i: np.setdiff1d(tr, [i]), use_d1lr)
        dte = build(te, lambda i: tr, use_d1lr)
        recall += list(dte.groupby("qid")["y"].max().reindex(te).fillna(0).values)
        preds.update(predict(fit(dtr), dte).to_dict())
    ref = G.ref3.values
    for name, sel in [("dev", G.split.values == "dev"), ("train", G.split.values == "train")]:
        ids = [i for i in train_idx if sel[i]]
        if ids:
            acc = np.mean([preds.get(i, [""])[0] == ref[i] for i in ids]); t5 = np.mean([ref[i] in preds.get(i, []) for i in ids])
            print(f"  [{label}] CV on {name}: top1 {acc:.3f} top5 {t5:.3f} (n={len(ids)})")
    print(f"  [{label}] candidate recall {np.mean(recall):.3f}")
    return preds
dev_idx = np.where((G.split == "dev").values & ok)[0]; trdev_idx = np.where(G.split.isin(["train", "dev"]).values & ok)[0]
print("baseline dev: D1 %.3f  W %.3f" % (np.mean(codes[p3[dev_idx].argmax(1)] == G.ref3.values[dev_idx]), np.mean(wcl[pw[dev_idx].argmax(1)] == G.ref3.values[dev_idx])))
def save_errors(preds, path):
    d4 = pd.read_csv(DRIVE + "/data/dictionary/icd10tm_th_en_4char.csv", dtype=str, keep_default_na=False)
    nm = d4[d4.is_heading.str.lower() == "true"].drop_duplicates("code3").set_index("code3").code3_th.to_dict()
    rows = []
    for i, p in preds.items():
        rows.append({"i": i, "split": G.split[i], "text": G.raw[i], "underlying": G.underlying[i], "ref": G.ref3[i], "ref_name": nm.get(G.ref3[i], ""),
                     "pred": p[0], "pred_name": nm.get(p[0], ""), "top5": " ".join(p), "conf": G.confidence[i], "ok": p[0] == G.ref3[i]})
    pd.DataFrame(rows).to_pickle(path)
if __name__ == "__main__":
    pb = cv_eval(trdev_idx, False, "B train+dev, weak-only bases")
    save_errors(pb, "cv_preds_B.pkl")
