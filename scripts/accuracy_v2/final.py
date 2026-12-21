"""ประเมินครั้งเดียวบนชุดทดสอบ 698 ข้อความ: ranker 3 หลัก (ฝึกด้วย train+dev ทั้งหมด) + ranker ตัวที่ 4"""
from _paths import DRIVE, REPO  # ตั้ง path และย้ายไปทำงานในโฟลเดอร์ผลลัพธ์
import os
os.environ["USE_WGOLD"] = "1"
import numpy as np, pandas as pd, pickle
import ranker as R
import fourth as F
G = R.G; ok = R.ok
trdev = np.where(G.split.isin(["train", "dev"]).values & ok)[0]
test = np.where((G.split == "test").values & ok)[0]
dtr = R.build(trdev, lambda i: np.setdiff1d(trdev, [i]), False)
dte = R.build(test, lambda i: trdev, False)
recall = dte.groupby("qid")["y"].max().reindex(test).fillna(0).mean()
pred = R.predict(R.fit(dtr), dte).to_dict()
p3 = np.array([pred.get(i, [""])[0] for i in test]); top5 = [pred.get(i, []) for i in test]
pr = F.priors(trdev)
ms = F.fit(F.frame(trdev, pr, lambda i: G.ref3[i]))
c4 = F.choose(ms, F.frame(test, pr, lambda i: pred.get(i, ["R99"])[0])).to_dict()
p4 = np.array([c4.get(i, "") for i in test])
ref3, ref4 = G.ref3.values[test], G.ref4.values[test]
# baseline (ระบบเดิม: D1 + รหัส 4 หลักจากการค้นพจนานุกรม) จากไฟล์ผลก่อนหน้า
Z = np.load("probs.npz"); M = pickle.load(open("meta.pkl", "rb")); codes = np.array(M["codes"])
b3 = codes[Z["p3"][test].argmax(1)]
rng = np.random.default_rng(0)
def ci(x):
    x = np.asarray(x, float); bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return f"{x.mean():.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"
print(f"TEST n={len(test)}  candidate recall {recall:.3f}")
print("3-char top1  new", ci(p3 == ref3), "| old D1", ci(b3 == ref3))
print("3-char top5  new", ci([r in t for r, t in zip(ref3, top5)]))
print("4-char exact new", ci(p4 == ref4), "| old 0.451 (D1 + dictionary)")
print("4th char given 3-char right: %.3f" % np.mean((p4 == ref4)[p3 == ref3]))
conf = G.confidence.values[test]
for c in sorted(set(conf)):
    m = conf == c
    print(f"  ref confidence {c}: n={m.sum()} 3-char {np.mean(p3[m] == ref3[m]):.3f} 4-char {np.mean(p4[m] == ref4[m]):.3f}")
pd.DataFrame({"id": G.id.values[test], "text": G.raw.values[test], "ref4": ref4, "pred3": p3, "pred4": p4, "top5": [" ".join(t) for t in top5],
              "conf": conf}).to_csv("test_predictions_v2.csv", index=False, encoding="utf-8-sig")
