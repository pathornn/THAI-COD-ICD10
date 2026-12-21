"""ฝึก ranker 3 หลักและตัวที่ 4 ด้วย train+dev ทั้งหมด แล้วส่งออกเป็น JSON (ไม่ต้องมี lightgbm ตอนใช้งาน)"""
from _paths import DRIVE, REPO  # ตั้ง path และย้ายไปทำงานในโฟลเดอร์ผลลัพธ์
import os, json
os.environ["USE_WGOLD"] = "1"
import numpy as np, pandas as pd
import ranker as R, fourth as F
G = R.G; trdev = np.where(G.split.isin(["train", "dev"]).values & R.ok)[0]
def flat(model):
    out = []
    for t in model.booster_.dump_model()["tree_info"]:
        feat, thr, left, right, dl, val = [], [], [], [], [], []
        def walk(n):
            i = len(feat); feat.append(-1); thr.append(0.0); left.append(-1); right.append(-1); dl.append(1); val.append(0.0)
            if "leaf_value" in n:
                val[i] = n["leaf_value"]; return i
            assert n["decision_type"] == "<=", n["decision_type"]
            feat[i] = n["split_feature"]; thr[i] = n["threshold"]; dl[i] = int(n["default_left"])
            left[i] = walk(n["left_child"]); right[i] = walk(n["right_child"]); return i
        walk(t["tree_structure"])
        out.append({"f": feat, "t": thr, "l": left, "r": right, "v": val})
    return out
dtr = R.build(trdev, lambda i: np.setdiff1d(trdev, [i]), False)
bag3 = R.fit(dtr)
pr = F.priors(trdev)
ms4 = F.fit(F.frame(trdev, pr, lambda i: G.ref3[i]))
gold = pd.DataFrame({"text": G.raw.values[trdev], "clean": G.clean.values[trdev], "underlying": G.underlying.values[trdev], "ref3": G.ref3.values[trdev], "ref4": G.ref4.values[trdev]})
json.dump({"version": "coda-v2-20261220", "feats3": R.FEATS, "feats4": F.FEATS, "mech": sorted(R.MECH),
           "rank3": [flat(m) for m in bag3.ms], "rank4": [flat(m) for m in ms4],
           "prior4": pr, "weak_prior": {k: float(v) for k, v in R.wprior.items()},
           "label_source": "draft (annotate_A.xlsx) train+dev 797",
           "cv": {"code3_top1": 0.701, "fourth_given_code3": 0.826},
           "test": {"code3_top1": 0.688, "code3_top5": 0.865, "code4_exact": 0.617, "n": 698}},
          open("coda_v2_rankers.json", "w"), ensure_ascii=False)
gold.to_csv("coda_v2_gold_ref.csv", index=False, encoding="utf-8-sig")
# ตรวจว่า predictor แบบ numpy ให้ผลเท่ากับ lightgbm
from ranker_v2 import Forest
f = Forest(json.load(open("coda_v2_rankers.json"))["rank3"])
X = dtr[R.FEATS].values[:500].astype(float)
print("max diff", np.abs(f.predict(X) - bag3.predict(dtr[R.FEATS].iloc[:500])).max())
