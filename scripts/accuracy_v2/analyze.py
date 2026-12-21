from _paths import DRIVE, REPO  # ตั้ง path และย้ายไปทำงานในโฟลเดอร์ผลลัพธ์
import pickle, json, numpy as np, pandas as pd, re
G = pd.read_pickle("gold_all.pkl"); Z = np.load("probs.npz"); M = pickle.load(open("meta.pkl", "rb"))
codes = np.array(M["codes"]); lrc = np.array(M["lr_classes"])
G = G[G["uncodable"].astype(str).str.lower() != "true"].copy()
idx = G.index.values
p3, plr = Z["p3"][idx], Z["plr"][idx]
G["d1"] = codes[p3.argmax(1)]; G["lr"] = lrc[plr.argmax(1)]
G["b5"] = [ (M["raw4"][i][0][0][:3] if M["raw4"][i] else "") for i in idx]
G["in_space"] = G["ref3"].isin(set(codes))
top5 = np.argsort(-p3, 1)[:, :5]; G["d1_top5"] = [set(codes[r]) for r in top5]
for s in ["train", "dev", "test"]:
    g = G[G.split == s]
    print(f"\n== {s} n={len(g)}")
    print(f"  D1 3-char acc {np.mean(g.d1 == g.ref3):.3f} | top5 {np.mean([r in t for r, t in zip(g.ref3, g.d1_top5)]):.3f} | LR {np.mean(g.lr == g.ref3):.3f} | B5 {np.mean(g.b5 == g.ref3):.3f}")
    print(f"  ref code3 in D1 label space (212 codes): {g.in_space.mean():.3f}  -> ceiling for D1")
    has_w = g.weak3.fillna("").str.len() == 3
    print(f"  weak label coverage {has_w.mean():.3f}, weak acc where present {np.mean(g.weak3[has_w] == g.ref3[has_w]):.3f}")
    for src, gg in g[has_w].groupby("source"):
        print(f"     source={src:12s} n={len(gg):4d} acc={np.mean(gg.weak3 == gg.ref3):.3f}")
    print(f"  oracle any(D1,LR,B5,weak) {np.mean([(r in {a,b,c,d}) for r,a,b,c,d in zip(g.ref3,g.d1,g.lr,g.b5,g.weak3)]):.3f}")
    # 4-char stats
    four = g.ref4.str.len() == 4
    print(f"  refs with 4th char {four.mean():.3f}; of those end with 9: {g.ref4[four].str.endswith('9').mean():.3f}")
# ข้อความซ้ำ: test/dev ซ้ำกับ train (gold) หรือกันเอง
norm = lambda s: re.sub(r"\s+", "", str(s))
G["n"] = G["clean"].map(norm)
tr = G[G.split == "train"]; trmap = tr.groupby("n")["ref3"].agg(lambda x: x.mode()[0])
for s in ["dev", "test"]:
    g = G[G.split == s]; hit = g.n.isin(trmap.index)
    print(f"{s}: exact duplicate of a gold-train text {hit.mean():.3f}; acc of copying train label {np.mean(g[hit].n.map(trmap) == g[hit].ref3) if hit.any() else float('nan'):.3f}")
# ข้อความซ้ำในคลังทั้งหมด
CT = pd.read_parquet(DRIVE + "/data/interim/corpus_tokens.parquet", columns=["id", "raw"])
vc = CT["raw"].astype(str).map(norm).value_counts()
t = G[G.split == "test"]
print("test texts that occur >1 times in corpus:", np.mean(t.raw.map(norm).map(vc).fillna(1) > 1).round(3))
# error buckets on dev+test for D1
E = G[G.split.isin(["dev", "test"])].copy()
E["ch_ok"] = [c == r for c, r in zip(E.d1.map(lambda c: c[0]), E.ref3.map(lambda c: c[0]))]
E["grp"] = np.select([E.ref3.str[0].isin(list("VWXY")), E.ref3.str[0] == "R", E.ref3.str[0].isin(list("ST"))], ["external V-Y", "ill-defined R", "injury S-T"], "disease")
print("\nD1 accuracy by reference group (dev+test):")
print(E.groupby("grp").apply(lambda g: pd.Series({"n": len(g), "acc": np.mean(g.d1 == g.ref3), "top5": np.mean([r in t for r, t in zip(g.ref3, g.d1_top5)]), "in_space": g.in_space.mean()})).round(3))
print("\nmost common D1 errors (ref -> pred), dev+test:")
err = E[E.d1 != E.ref3]
print((err.ref3 + " -> " + err.d1).value_counts().head(25).to_string())
print("\nconfidence of reference labels vs D1 acc:")
print(E.groupby("confidence").apply(lambda g: pd.Series({"n": len(g), "acc": np.mean(g.d1 == g.ref3)})).round(3))
E.to_pickle("devtest_err.pkl")
