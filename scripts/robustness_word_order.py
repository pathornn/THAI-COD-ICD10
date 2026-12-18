"""ทดสอบความทนต่อการสลับลำดับคำ บนชุดทดสอบ (698 ข้อความ) ด้วย B5 (retrieval) และ D1 (Dense บน TF-IDF)
รหัสคำตอบไม่เปลี่ยน เพราะความหมายเดิม ยกเว้น T3 (สลับรายการภาวะ) ที่ควรดูความคงที่ของคำทำนายเป็นหลัก
T5 ใช้คำเชื่อม "จึงเกิด" ที่ไม่อยู่ในกฎ เพื่อดูว่าจุดอ่อนเรื่องคำเชื่อมที่ไม่รู้จักยังเหลืออยู่แค่ไหน
รัน: python scripts/robustness_word_order.py  (ต้องมีโมเดลจาก 04–08 ใน models/ และ gold test)"""
import os, sys, json, re, random
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, scipy.sparse as sp, joblib, keras
from scipy.stats import binomtest
import config, preprocess as pp, retrieval as R, gold, evaluate as ev
MOD = config.MODELS
lsI = R.load_label_space(include_injury=True)
code2ch = dict(zip(lsI["code"].str[:3], lsI["chapter"])); code2ch["X59"] = "XX"
icd = joblib.load(MOD / "tfidf_retriever.joblib"); icd.k = 100
d1_tf = joblib.load(MOD / "d1_tfidf.joblib")
D1 = keras.models.load_model(MOD / "d1.keras"); CH = json.load(open(MOD / "d_meta.json"))["chapters"]
D1c3 = keras.models.load_model(MOD / "d1_code3.keras"); CODES = json.load(open(MOD / "d1_code3_meta.json"))["codes"]

CT = pd.read_parquet(config.INTERIM / "corpus_tokens.parquet", columns=["id", "raw"])
lab, _ = gold.load_labels("auto", splits=("test",), allow_test=True)
TE = lab.drop(columns=[c for c in ("text",) if c in lab]).merge(CT, on="id", how="left")
TE["chapter"] = TE["code3"].map(code2ch); TE["uncodable"] = TE.get("uncodable", False)
TE = TE[~TE["uncodable"]].reset_index(drop=True)
LAB = sorted(TE["chapter"].unique())

def predict(raws):
    P = [pp.preprocess(r) for r in raws]
    df = pd.DataFrame({"text": [p["text"] for p in P], "underlying": [p["underlying"] for p in P],
                       "tokens": [" ".join(p["tokens"]) for p in P]})
    b5, _ = icd.search_prepared(df["underlying"].tolist(), df["text"].tolist(), k3=10)
    ch = (df["underlying"].fillna("") + " | " + df["text"].fillna("")).tolist()
    X = sp.hstack([d1_tf["char_vec"].transform(ch), d1_tf["word_vec"].transform(df["tokens"])]).tocsr()
    pc = D1.predict(X, batch_size=1024, verbose=0); p3 = D1c3.predict(X, batch_size=1024, verbose=0)
    return {"B5": {"ch": np.array([code2ch.get(r[0], "none") if r else "none" for r in b5]), "rank": b5},
            "D1": {"ch": np.array([CH[j] for j in pc.argmax(1)]),
                   "rank": [[CODES[j] for j in row] for row in np.argsort(-p3, axis=1)[:, :10]]},
            "underlying": df["underlying"].tolist()}

# ---------------- การดัดแปลงข้อความ
BACK = re.compile(rf"\s*(อันเนื่องจาก|{pp.CAUSE_BACK})\s*")
ANY_CAUSAL = pp.CAUSAL
def one_back_split(t):
    """คืน (A, B) ถ้าข้อความเป็น "A <ตัวเชื่อมย้อนหลัง> B" แบบมีตัวเชื่อมเชิงเหตุตัวเดียว"""
    if pp.SPATIAL_FROM.search(t) or pp.RELATIVE_FWD.search(t): return None
    if len(ANY_CAUSAL.findall(t)) != 1: return None
    m = BACK.search(t)
    if not m: return None
    a, b = t[:m.start()].strip(), t[m.end():].strip()
    if len(a) < 3 or len(b) < 3: return None
    return a, b

def t1(t):  # A จาก B -> B ทำให้ A
    s = one_back_split(t); return None if s is None else f"{s[1]}ทำให้{s[0]}"
def t2(t):  # A จาก B -> B นำไปสู่ A (เดิมระบบไม่รู้จัก เพิ่มในกฎของ preprocess.py แล้ว)
    s = one_back_split(t); return None if s is None else f"{s[1]} นำไปสู่ {s[0]}"
def t5(t):  # A จาก B -> B จึงเกิด A (คำเชื่อมที่ไม่อยู่ในกฎทั้งเก่าและใหม่ ใช้ดูว่าจุดอ่อนยังเหลืออยู่ไหม)
    s = one_back_split(t); return None if s is None else f"{s[1]} จึงเกิด {s[0]}"
LIST = re.compile(r"\s*(?:,|，|;|\+|/|และ)\s*|\s+")
def t3(t):  # สลับรายการภาวะ (ไม่มีคำเชื่อมเชิงเหตุ)
    if ANY_CAUSAL.search(t): return None
    parts = [p for p in LIST.split(t) if p and len(p) >= 2]
    if len(parts) < 2: return None
    return " ".join(parts[::-1])
STOPSWAP = {"จาก", "เนื่องจาก", "ทำให้", "และ", "ร่วมกับ", "ใน", "ที่", "ของ", "กับ", "มี", "เป็น", "ภาวะ", "โรค", "การ"}
def t4(t, rng):  # สลับคำติดกัน 1 คู่
    toks = pp.tokenize(t)
    idx = [i for i in range(len(toks) - 1) if toks[i].strip() and toks[i + 1].strip()
           and re.search("[ก-๙]", toks[i]) and re.search("[ก-๙]", toks[i + 1])
           and len(toks[i]) >= 2 and len(toks[i + 1]) >= 2
           and toks[i] not in STOPSWAP and toks[i + 1] not in STOPSWAP]
    if not idx: return None
    i = rng.choice(idx); toks = toks[:]; toks[i], toks[i + 1] = toks[i + 1], toks[i]
    return "".join(toks)

base_clean = [pp.preprocess(r, do_tokenize=False)["text"] for r in TE["raw"]]   # หลังตัดคำสันนิษฐานและคำฟุ่มเฟือย
rng = random.Random(42)
PERT = {
    "T1 กลับลำดับเหตุ: A จาก B → B ทำให้ A": [t1(t) for t in base_clean],
    "T2 กลับลำดับเหตุด้วย นำไปสู่: B นำไปสู่ A": [t2(t) for t in base_clean],
    "T5 กลับลำดับเหตุด้วยคำเชื่อมที่ไม่อยู่ในกฎ: B จึงเกิด A": [t5(t) for t in base_clean],
    "T3 สลับลำดับรายการภาวะ (ไม่มีคำเชื่อมเชิงเหตุ)": [t3(t) for t in base_clean],
}
for sd in (1, 2, 3):
    r_ = random.Random(sd)
    PERT[f"T4 สลับคำที่อยู่ติดกัน 1 คู่ (สุ่ม, seed {sd})"] = [t4(t, r_) for t in base_clean]
print("ทำนายต้นฉบับ…")
O = predict(TE["raw"].tolist())
g, g3 = TE["chapter"].values, TE["code3"].tolist()
for m in ("B5", "D1"):
    print(m, "ต้นฉบับทั้งชุด: macroF1 %.4f acc %.4f R@1 %.4f R@5 %.4f" % (ev.macro_f1(g, O[m]["ch"], LAB), np.mean(O[m]["ch"] == g),
          R.recall_at_k(g3, O[m]["rank"], 1), R.recall_at_k(g3, O[m]["rank"], 5)))
rows, ex = [], []
for name, new in PERT.items():
    idx = [i for i, x in enumerate(new) if x]
    Pn = predict([new[i] for i in idx])
    for m in ("B5", "D1"):
        o_ch, n_ch = O[m]["ch"][idx], Pn[m]["ch"]
        o_r = [O[m]["rank"][i] for i in idx]; n_r = Pn[m]["rank"]
        gg, gg3 = g[idx], [g3[i] for i in idx]
        top_o = [r[0] if r else "" for r in o_r]; top_n = [r[0] if r else "" for r in n_r]
        ok_o = np.array([a == b for a, b in zip(top_o, gg3)]); ok_n = np.array([a == b for a, b in zip(top_n, gg3)])
        b_, c_ = int((ok_o & ~ok_n).sum()), int((~ok_o & ok_n).sum())
        rows.append({"การดัดแปลง": name, "โมเดล": m, "n": len(idx),
                     "acc_หมวด_เดิม": np.mean(o_ch == gg), "acc_หมวด_ใหม่": np.mean(n_ch == gg),
                     "R@1_เดิม": R.recall_at_k(gg3, o_r, 1), "R@1_ใหม่": R.recall_at_k(gg3, n_r, 1),
                     "R@5_เดิม": R.recall_at_k(gg3, o_r, 5), "R@5_ใหม่": R.recall_at_k(gg3, n_r, 5),
                     "หมวดเหมือนเดิม": np.mean(o_ch == n_ch), "รหัสอันดับ1เหมือนเดิม": np.mean(np.array(top_o) == np.array(top_n)),
                     "ถูกเป็นผิด": b_, "ผิดเป็นถูก": c_, "p_McNemar": binomtest(min(b_, c_), b_ + c_, 0.5).pvalue if b_ + c_ else 1.0})
    for j, i in enumerate(idx):
        ex.append({"การดัดแปลง": name.split(" ")[0], "id": TE["id"][i], "ต้นฉบับ": base_clean[i], "ดัดแปลง": new[i], "รหัสอ้างอิง": g3[i],
                   "สาเหตุพื้นฐาน_เดิม": O["underlying"][i], "สาเหตุพื้นฐาน_ใหม่": Pn["underlying"][j],
                   "B5_เดิม": O["B5"]["rank"][i][0] if O["B5"]["rank"][i] else "", "B5_ใหม่": Pn["B5"]["rank"][j][0] if Pn["B5"]["rank"][j] else "",
                   "D1_เดิม": O["D1"]["rank"][i][0], "D1_ใหม่": Pn["D1"]["rank"][j][0]})
res = pd.DataFrame(rows); exd = pd.DataFrame(ex)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(res.round(3).to_string(index=False))
res.to_csv(config.REPORTS / "robustness_word_order.csv", index=False, encoding="utf-8-sig")
exd.to_csv(config.REPORTS / "robustness_word_order_examples.csv", index=False, encoding="utf-8-sig")
