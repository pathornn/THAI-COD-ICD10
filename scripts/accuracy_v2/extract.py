"""ดึงผลของทุกโมเดลบนชุด gold ทั้ง 1,500 ข้อความ (train/dev/test) เก็บไว้ทดลองเร็ว ๆ"""
from _paths import DRIVE, REPO  # ตั้ง path และย้ายไปทำงานในโฟลเดอร์ผลลัพธ์
import os, sys, json, pickle
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow
import numpy as np, pandas as pd, scipy.sparse as sp
import config, gold, preprocess as pp
from predict import CodingPipeline
pipe = CodingPipeline(attention=False, explain_lr=True, spell=False)
lab, _ = gold.load_labels("auto", splits=("train", "dev", "test"), allow_test=True)
CT = pd.read_parquet(config.INTERIM / "corpus_tokens.parquet", columns=["id", "raw"])
G = lab.drop(columns=["text"]).merge(CT, on="id", how="left")
G["raw"] = G["raw"].fillna("").astype(str)
G["ref4"] = G["ucod_code"].astype(str).str.replace(".", "", regex=False).str.strip().str.upper()
G["ref3"] = G["ref4"].str[:3]
P = [pp.preprocess(t) for t in G["raw"]]
X = pipe.features(P)
pch = pipe.d1.predict(X, batch_size=512, verbose=0)
p3 = pipe.d1c3.predict(X, batch_size=512, verbose=0)
icd = pipe.icd; icd.k = 200
_, raw4 = icd.search_prepared([p["underlying"] for p in P], [p["text"] for p in P], k3=20)
ill = pipe.illdef_proba(P)
lr = pipe.lr
Xl = sp.hstack([lr["char_vec"].transform([f"{p['underlying']} | {p['text']}" for p in P]),
                lr["word_vec"].transform([" ".join(p["tokens"]) for p in P])]).tocsr()
plr = lr["clf"].predict_proba(Xl)
w = pd.read_parquet(config.DATA / "weak" / "weak_labels.parquet", columns=["id", "weak3", "source", "n_sources", "sources_agree", "rule", "emb", "ret", "ret_score"])
G = G.merge(w, on="id", how="left")
G["clean"] = [p["text"] for p in P]; G["underlying"] = [p["underlying"] for p in P]
G["tokens"] = [" ".join(p["tokens"]) for p in P]
G["flags"] = [json.dumps({k: bool(p[k]) for k in ("is_unknown", "is_senility", "is_hedged", "is_empty")}) for p in P]
G = G.astype({c: str for c in G.columns if G[c].dtype == object}); G.to_pickle("gold_all.pkl")
np.savez_compressed("probs.npz", pch=pch, p3=p3, plr=plr, ill=ill)
pickle.dump({"raw4": raw4, "codes": pipe.codes, "chapters": pipe.chapters, "lr_classes": list(lr["clf"].classes_)}, open("meta.pkl", "wb"))
print("done", G.shape, p3.shape, plr.shape)
