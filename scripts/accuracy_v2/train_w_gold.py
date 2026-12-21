"""W+gold แบบ cross-fit: ฝึก W ด้วย weak + พจนานุกรม + gold ของ fold อื่น แล้วทำนายเฉพาะ fold ที่กันไว้ (กันข้อมูลรั่ว)
fold = 0..4 ใช้ train+dev ที่เหลือ, fold = all ใช้ train+dev ทั้งหมด (สำหรับทำนาย test)"""
from _paths import DRIVE, REPO  # ตั้ง path และย้ายไปทำงานในโฟลเดอร์ผลลัพธ์
import os, sys, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf, keras
import numpy as np, pandas as pd, scipy.sparse as sp, joblib
from sklearn.model_selection import KFold
import preprocess as pp
fold = sys.argv[1]
G = pd.read_pickle("gold_all.pkl").reset_index(drop=True)
ok = (G.uncodable.astype(str).str.lower() != "true").values
trdev = np.where(G.split.isin(["train", "dev"]).values & ok)[0]
if fold == "all":
    use = trdev
else:
    a, b = list(KFold(5, shuffle=True, random_state=0).split(trdev))[int(fold)]
    use = trdev[a]
w = pd.read_parquet(DRIVE + "/data/weak/weak_labels.parquet", columns=["text", "underlying", "tokens", "weak3"])
w = w[w.weak3.fillna("") != ""].drop_duplicates("text")
w = w.sample(frac=1, random_state=0); w = w[w.groupby("weak3").cumcount() < 3000]
d = pd.read_csv(DRIVE + "/data/dictionary/icd10tm_th_en_4char.csv", dtype=str, keep_default_na=False)
names = d[d.name_th != ""][["name_th", "code3"]].drop_duplicates()
P = [pp.preprocess(n) for n in names.name_th]
dd = pd.DataFrame({"text": [p["text"] for p in P], "underlying": [p["underlying"] for p in P], "tokens": [" ".join(p["tokens"]) for p in P], "weak3": names.code3.values})
gg = pd.DataFrame({"text": G.clean.values[use], "underlying": G.underlying.values[use], "tokens": G.tokens.values[use], "weak3": G.ref3.values[use]})
D = pd.concat([w.assign(src="weak"), dd.assign(src="dict"), gg.assign(src="gold")], ignore_index=True)
D["chartext"] = D.underlying.fillna("") + " | " + D.text.fillna("")
V = joblib.load("w_vec.joblib"); cv, wv = V["cv"], V["wv"]
X = sp.hstack([cv.transform(D.chartext), wv.transform(D.tokens.fillna(""))]).tocsr().astype(np.float32)
classes = V["classes"]; cid = {c: i for i, c in enumerate(classes)}
D = D[D.weak3.isin(cid)]; X = X[D.index.values]; y = D.weak3.map(cid).values
sw = np.select([D.src == "dict", D.src == "gold"], [2.0, 10.0], 1.0)
inp = keras.Input(shape=(X.shape[1],), sparse=True)
h = keras.layers.Dropout(0.4)(keras.layers.Dense(512, activation="relu")(inp))
model = keras.Model(inp, keras.layers.Dense(len(classes), activation="softmax")(h))
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
for ep in range(4):
    idx = np.random.RandomState(ep).permutation(X.shape[0])
    for a0 in range(0, len(idx), 512):
        b0 = idx[a0:a0 + 512]; m = X[b0].tocoo()
        model.train_on_batch(tf.sparse.reorder(tf.SparseTensor(np.c_[m.row, m.col], m.data, m.shape)), y[b0], sample_weight=sw[b0])
Xg = sp.hstack([cv.transform(G.underlying.fillna("") + " | " + G.clean.fillna("")), wv.transform(G.tokens.fillna(""))]).tocsr().astype(np.float32)
np.save(f"pwg_{fold}.npy", model.predict(Xg, batch_size=256, verbose=0).astype(np.float16))
if fold == "all":
    W = model.get_weights()
    np.savez_compressed("w_gold_weights.npz", **{f"w{i}": x.astype(np.float16) for i, x in enumerate(W)})
print("fold", fold, "done", flush=True)
