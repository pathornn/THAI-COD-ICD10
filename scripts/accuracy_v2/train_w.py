"""โมเดลฐาน W: ฝึกด้วย weak labels ทั้งหมด (220k) + ชื่อโรคในพจนานุกรม (ทุกรหัส 3 หลัก) ไม่ใช้ gold เลย"""
from _paths import DRIVE, REPO  # ตั้ง path และย้ายไปทำงานในโฟลเดอร์ผลลัพธ์
import os, sys, time, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf, keras
import numpy as np, pandas as pd, scipy.sparse as sp, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
import preprocess as pp
t0 = time.time()
w = pd.read_parquet(DRIVE + "/data/weak/weak_labels.parquet", columns=["text", "underlying", "tokens", "weak3"])
w = w[w.weak3.fillna("") != ""].drop_duplicates("text")
CAP = int(os.environ.get("CAP", 3000))
w = w.sample(frac=1, random_state=0); w = w[w.groupby("weak3").cumcount() < CAP]
d = pd.read_csv(DRIVE + "/data/dictionary/icd10tm_th_en_4char.csv", dtype=str, keep_default_na=False)
names = d[d.name_th != ""][["name_th", "code3"]].drop_duplicates()
P = [pp.preprocess(n) for n in names.name_th]
dd = pd.DataFrame({"text": [p["text"] for p in P], "underlying": [p["underlying"] for p in P],
                   "tokens": [" ".join(p["tokens"]) for p in P], "weak3": names.code3.values})
D = pd.concat([w.assign(src="weak"), dd.assign(src="dict")], ignore_index=True)
D["chartext"] = D.underlying.fillna("") + " | " + D.text.fillna("")
assert D.weak3.notna().all()
print("train rows", len(D), "classes", D.weak3.nunique(), "prep", round(time.time() - t0))
cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), max_features=60000, sublinear_tf=True, min_df=2)
wv = TfidfVectorizer(analyzer=str.split, max_features=30000, sublinear_tf=True, min_df=2)
X = sp.hstack([cv.fit_transform(D.chartext), wv.fit_transform(D.tokens.fillna(""))]).tocsr().astype(np.float32)
classes = sorted(D.weak3.unique()); cid = {c: i for i, c in enumerate(classes)}
y = D.weak3.map(cid).values
sw = np.where(D.src == "dict", 2.0, 1.0)
def gen(Xs, ys, ws, bs=512):
    idx = np.random.permutation(Xs.shape[0])
    for a in range(0, len(idx), bs):
        b = idx[a:a + bs]; m = Xs[b].tocoo()
        yield tf.sparse.reorder(tf.SparseTensor(np.c_[m.row, m.col], m.data, m.shape)), ys[b], ws[b]
inp = keras.Input(shape=(X.shape[1],), sparse=True)
h = keras.layers.Dense(512, activation="relu")(inp)
h = keras.layers.Dropout(0.4)(h)
out = keras.layers.Dense(len(classes), activation="softmax")(h)
model = keras.Model(inp, out)
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
for ep in range(int(os.environ.get("EPOCHS", 4))):
    t1 = time.time(); losses = []
    for xb, yb, wb in gen(X, y, sw):
        losses.append(float(model.train_on_batch(xb, yb, sample_weight=wb)))
    print("epoch", ep, "loss", round(np.mean(losses), 4), round(time.time() - t1), "s", flush=True)
model.save("w_model.keras")
joblib.dump({"cv": cv, "wv": wv, "classes": classes}, "w_vec.joblib")
print("total", round(time.time() - t0))
