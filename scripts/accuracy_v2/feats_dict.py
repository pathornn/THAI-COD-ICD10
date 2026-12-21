"""ความคล้ายระหว่างข้อความ (สาเหตุพื้นฐาน / ทั้งข้อความ / ภาวะอื่นในลำดับ) กับชื่อโรคของทุกรหัส 3 หลักในพจนานุกรม"""
from _paths import DRIVE, REPO  # ตั้ง path และย้ายไปทำงานในโฟลเดอร์ผลลัพธ์
import sys, pickle, numpy as np, pandas as pd, joblib, scipy.sparse as sp
import preprocess as pp
G = pd.read_pickle("gold_all.pkl").reset_index(drop=True)
V = joblib.load("w_vec.joblib"); cv = V["cv"]
d = pd.read_csv(DRIVE + "/data/dictionary/icd10tm_th_en_4char.csv", dtype=str, keep_default_na=False)
d = d[d.name_th != ""]
names = [pp.preprocess(n, do_tokenize=False)["text"] for n in d.name_th]
N = cv.transform(names).tocsr()
codes3 = d.code3.values
c3_list = sorted(set(codes3)); c3_idx = {c: i for i, c in enumerate(c3_list)}
rows = np.array([c3_idx[c] for c in codes3])
P = [pp.preprocess(t, do_tokenize=False) for t in G.raw]
U = cv.transform([p["underlying"] for p in P]); T = cv.transform([p["text"] for p in P])
other = [" ".join(s["text"] for s in p["segments"] if s["role"] not in ("underlying", "single")) for p in P]
O = cv.transform(other)
def maxsim(Q):
    S = (Q @ N.T).tocsr()   # n_gold x n_names
    out = np.zeros((Q.shape[0], len(c3_list)), dtype=np.float32)
    for i in range(S.shape[0]):
        r = S.getrow(i)
        if r.nnz:
            np.maximum.at(out[i], rows[r.indices], r.data)
    return out
res = {"c3_list": c3_list, "sim_u": maxsim(U), "sim_t": maxsim(T), "sim_o": maxsim(O), "n_seg": np.array([len(p["segments"]) for p in P])}
pickle.dump(res, open("dict_sims.pkl", "wb"))
print({k: v.shape for k, v in res.items() if hasattr(v, "shape")})
