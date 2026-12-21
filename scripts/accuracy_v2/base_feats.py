from _paths import DRIVE, REPO  # ตั้ง path และย้ายไปทำงานในโฟลเดอร์ผลลัพธ์
import os, sys, pickle
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf, keras
import numpy as np, pandas as pd, scipy.sparse as sp, joblib
G = pd.read_pickle("gold_all.pkl")
V = joblib.load("w_vec.joblib"); cv, wv, classes = V["cv"], V["wv"], np.array(V["classes"])
model = keras.models.load_model("w_model.keras")
def feats(df):
    return sp.hstack([cv.transform(df.underlying.fillna("") + " | " + df.clean.fillna("")), wv.transform(df.tokens.fillna(""))]).tocsr().astype(np.float32)
Xg = feats(G)
pw = model.predict(Xg, batch_size=256, verbose=0)
# kNN บนคลัง weak (ข้อความที่มี weak label ทั้งหมด)
w = pd.read_parquet(DRIVE + "/data/weak/weak_labels.parquet", columns=["text", "underlying", "weak3"])
w = w[w.weak3.fillna("") != ""].drop_duplicates("text").reset_index(drop=True)
Cw = cv.transform(w.underlying.fillna("") + " | " + w.text.fillna("")).tocsr().astype(np.float32)
Cg = cv.transform(G.underlying.fillna("") + " | " + G.clean.fillna("")).tocsr().astype(np.float32)
S = (Cg @ Cw.T).tocsr()
knn = []
wl = w.weak3.values
for i in range(S.shape[0]):
    row = S.getrow(i); 
    if row.nnz == 0: knn.append({}); continue
    top = np.argsort(-row.data)[:20]
    sc = {}
    for j, s in zip(row.indices[top], row.data[top]):
        sc[wl[j]] = sc.get(wl[j], 0) + s ** 4
    tot = sum(sc.values()) or 1
    knn.append({k: (v / tot, float(row.data[top].max())) for k, v in sc.items()})
pickle.dump({"pw": pw, "w_classes": classes, "knn": knn, "knn_top1sim": [max((v[1] for v in d.values()), default=0) for d in knn]}, open("base_w.pkl", "wb"))
for s in ["dev", "test"]:
    m = (G.split == s).values & (G.uncodable.astype(str).str.lower() != "true").values
    ref = G.ref3.values[m]
    tw = classes[pw[m].argmax(1)]
    t5 = [set(classes[np.argsort(-r)[:5]]) for r in pw[m]]
    kk = np.array([max(d, key=lambda c: d[c][0]) if d else "" for d in np.array(knn, dtype=object)[m]])
    print(s, "W acc %.3f top5 %.3f | kNN-weak acc %.3f" % ((tw == ref).mean(), np.mean([r in t for r, t in zip(ref, t5)]), (kk == ref).mean()))
