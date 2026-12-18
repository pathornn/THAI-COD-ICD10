"""ทดสอบความทนต่อคำพ้องความหมาย ตัวย่อ/ภาษาอังกฤษ และการเขียนอ้อมแบบภาษาชาวบ้าน บนชุดทดสอบ
แทนคำในข้อความด้วยคำที่ความหมายเดิมและรหัส ICD-10 (3 หลัก) เดิม แล้วเทียบผลกับข้อความต้นฉบับ
ใช้ B5 (ค้นคืนจากพจนานุกรม) และ D1 (Dense บน TF-IDF) เหมือนการทดสอบลำดับคำ
สมมติฐาน: คำแทนแต่ละคู่ใน RULES ไม่เปลี่ยนรหัส 3 หลัก (ควรให้แพทย์/ผู้ให้รหัสตรวจรายการนี้อีกรอบ)
รัน: python scripts/robustness_paraphrase.py  (ต้องมีโมเดลจาก 04–08 ใน models/ และ gold test)"""
import os, sys, re
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import json, numpy as np, pandas as pd, scipy.sparse as sp, joblib
from scipy.stats import binomtest

ORG = {"ปอด": "lung", "ตับ(?!อ่อน)": "liver", "เต้านม": "breast", "ลำไส้ใหญ่": "colon", "ปากมดลูก": "cervix",
       "กระเพาะอาหาร": "stomach", "ตับอ่อน": "pancreas", "หลอดอาหาร": "esophagus", "ต่อมลูกหมาก": "prostate",
       "โพรงจมูก": "nasopharynx", "ท่อน้ำดี": "bile duct", "มดลูก": "uterus", "รังไข่": "ovary", "กระเพาะปัสสาวะ": "bladder"}
ORG_TH = "|".join(ORG)
def ca_eng(m):
    org = m.group(1)
    for k, v in ORG.items():
        if re.fullmatch(k, org): return f" CA {v} "
    return m.group(0)

# (หมวด, ชื่อกฎ, pattern, คำแทน, คำนี้อยู่ใน lexicon เดิมหรือไม่)
# lexicon: syn = synonyms.csv (ช่วยเฉพาะฝั่งพจนานุกรม B5), abbr = abbrev.csv (ขยายตัวย่อก่อนเข้าทุกโมเดล), - = ไม่มี
RULES = [
 # P1 คำพ้องความหมาย (ศัพท์ทางการ ↔ ศัพท์ที่แพทย์ไทยใช้ทั่วไป)
 ("P1", "ปอดอักเสบ→ปอดบวม", r"ปอดอักเสบ", "ปอดบวม", "syn"),
 ("P1", "ปอดบวม→ปอดอักเสบ", r"ปอดบวม(?!น้ำ)", "ปอดอักเสบ", "syn"),
 ("P1", "ปอดติดเชื้อ→ปอดอักเสบ", r"ปอดติดเชื้อ|ติดเชื้อ(?:ใน|ที่)ปอด", "ปอดอักเสบ", "syn"),
 ("P1", "ติดเชื้อในกระแสเลือด→เลือดเป็นพิษ", r"ติดเชื้อ(?:ใน)?กระแส(?:เลือด|โลหิต)", "เลือดเป็นพิษ", "syn"),
 ("P1", "เลือดเป็นพิษ→ติดเชื้อในกระแสเลือด", r"(?:เลือด|โลหิต)เป็นพิษ", "ติดเชื้อในกระแสเลือด", "syn"),
 ("P1", "เลือดออกในสมอง→เส้นเลือดในสมองแตก", r"เลือดออกในสมอง", "เส้นเลือดในสมองแตก", "syn"),
 ("P1", "เส้นเลือดในสมองแตก→เลือดออกในสมอง", r"(?:เส้น|หลอด)เลือด(?:ใน)?สมองแตก", "เลือดออกในสมอง", "syn"),
 ("P1", "หลอดเลือดสมองตีบ→สมองขาดเลือด", r"(?:หลอด|เส้น)เลือด(?:ใน)?สมอง(?:ตีบ(?:ตัน)?|อุดตัน)", "สมองขาดเลือด", "syn"),
 ("P1", "ความดันโลหิตสูง→ความดันเลือดสูง", r"ความดัน(?:โลหิต)?สูง", "ความดันเลือดสูง", "-"),
 ("P1", "หัวใจล้มเหลว→หัวใจวาย", r"หัวใจล้มเหลว", "หัวใจวาย", "syn"),
 ("P1", "หัวใจวาย→หัวใจล้มเหลว", r"หัวใจวาย", "หัวใจล้มเหลว", "syn"),
 ("P1", "ไตวายเรื้อรัง→โรคไตเรื้อรัง", r"(?:ภาวะ)?ไตวายเรื้อรัง", "โรคไตเรื้อรัง", "-"),
 ("P1", "โรคไตเรื้อรัง→ไตวายเรื้อรัง", r"(?:โรค)?ไตเรื้อรัง", "ไตวายเรื้อรัง", "-"),
 ("P1", "ไตวายเฉียบพลัน→ไตบาดเจ็บเฉียบพลัน", r"ไตวายเฉียบพลัน", "ไตบาดเจ็บเฉียบพลัน", "-"),
 ("P1", "กล้ามเนื้อหัวใจตาย↔ขาดเลือดเฉียบพลัน", r"กล้ามเนื้อหัวใจ(?:ตาย|ขาดเลือด)เฉียบพลัน", None, "syn"),
 ("P1", "น้ำท่วมปอด↔ปอดบวมน้ำ", r"น้ำท่วมปอด|ปอดบวมน้ำ", None, "syn"),
 ("P1", "หอบหืด→โรคหืด", r"(?:โรค)?หอบหืด", "โรคหืด", "-"),
 ("P1", "ผูกคอ↔แขวนคอ", r"ผูกคอ|แขวนคอ", None, "syn"),
 ("P1", "จักรยานยนต์↔มอเตอร์ไซค์", r"(?:รถ)?จักรยานยนต์|(?:รถ)?มอเตอร์ไซค์", None, "syn"),
 ("P1", "อุบัติเหตุจราจร→อุบัติเหตุทางถนน", r"อุบัติเหตุ(?:ทาง)?(?:การ)?จราจร(?:ทางบก)?", "อุบัติเหตุทางถนน", "syn"),
 ("P1", "ท้องเสีย↔ท้องร่วง", r"ท้องเสีย|ท้องร่วง", None, "syn"),
 ("P1", "ชราภาพ↔วัยชรา", r"(?:ชราภาพ|วัยชรา|แก่ชรา)", None, "syn"),
 ("P1", "สำลักอาหาร→อาหารติดคอ", r"สำลักอาหาร", "อาหารติดคอ", "syn"),
 # P2 ตัวย่อ/ภาษาอังกฤษที่แพทย์ไทยเขียนปน
 ("P2", "มะเร็ง+อวัยวะ→CA + อังกฤษ", rf"มะเร็ง(?:ที่|ของ)?({ORG_TH})", ca_eng, "-"),
 ("P2", "มะเร็ง→CA", r"มะเร็ง", "CA ", "abbr"),
 ("P2", "ปอดอักเสบ→pneumonia", r"ปอดอักเสบ|ปอดบวม(?!น้ำ)|ปอดติดเชื้อ|ติดเชื้อ(?:ใน|ที่)ปอด", "pneumonia", "-"),
 ("P2", "ช็อกจากติดเชื้อ→septic shock", r"(?:ภาวะ)?ช็อก(?:จาก(?:การ)?ติดเชื้อ)", "septic shock", "-"),
 ("P2", "ติดเชื้อในกระแสเลือด→sepsis", r"ติดเชื้อ(?:ใน)?กระแส(?:เลือด|โลหิต)|(?:เลือด|โลหิต)เป็นพิษ", "sepsis", "abbr"),
 ("P2", "เบาหวาน→DM", r"(?:โรค)?เบาหวาน", "DM", "abbr"),
 ("P2", "ความดันโลหิตสูง→HT", r"(?:โรค)?ความดัน(?:โลหิต)?สูง", "HT", "abbr"),
 ("P2", "ไตวายระยะสุดท้าย→ESRD", r"(?:ภาวะ)?ไต(?:วาย)?(?:เรื้อรัง)?ระยะสุดท้าย", "ESRD", "abbr"),
 ("P2", "ไตวายเรื้อรัง→CKD", r"(?:ภาวะ)?ไตวายเรื้อรัง|(?:โรค)?ไตเรื้อรัง", "CKD", "abbr"),
 ("P2", "ไตวายเฉียบพลัน→AKI", r"(?:ภาวะ)?ไตวายเฉียบพลัน", "AKI", "-"),
 ("P2", "กล้ามเนื้อหัวใจตายเฉียบพลัน→MI", r"กล้ามเนื้อหัวใจ(?:ตาย|ขาดเลือด)เฉียบพลัน", "MI", "abbr"),
 ("P2", "หัวใจล้มเหลว→heart failure", r"(?:ภาวะ)?หัวใจ(?:ล้มเหลว|วาย)", "heart failure", "-"),
 ("P2", "เลือดออกในสมอง→ICH", r"เลือดออกในสมอง|(?:เส้น|หลอด)เลือด(?:ใน)?สมองแตก", "ICH", "-"),
 ("P2", "สมองขาดเลือด→ischemic stroke", r"(?:หลอด|เส้น)เลือด(?:ใน)?สมอง(?:ตีบ(?:ตัน)?|อุดตัน)|สมองขาดเลือด", "ischemic stroke", "-"),
 ("P2", "โรคหลอดเลือดสมอง→stroke", r"โรคหลอดเลือดสมอง", "stroke", "-"),
 ("P2", "ปอดอุดกั้นเรื้อรัง→COPD", r"(?:โรค)?ปอดอุดกั้นเรื้อรัง", "COPD", "abbr"),
 ("P2", "วัณโรค→TB", r"วัณโรค", "TB", "abbr"),
 ("P2", "เอชไอวี/เอดส์→HIV", r"(?:การ)?ติดเชื้อเอชไอวี|เอชไอวี|เอดส์", "HIV", "abbr"),
 ("P2", "ตับแข็ง→cirrhosis", r"(?:โรค)?ตับแข็ง", "cirrhosis", "-"),
 ("P2", "หายใจล้มเหลว→respiratory failure", r"(?:ภาวะ)?(?:ระบบ)?(?:การ)?หายใจล้มเหลว", "respiratory failure", "-"),
 ("P2", "หัวใจหยุดเต้น→cardiac arrest", r"(?:ภาวะ)?หัวใจหยุดเต้น", "cardiac arrest", "-"),
 ("P2", "เลือดออกทางเดินอาหาร→GI bleeding", r"(?:ภาวะ)?เลือดออกใน(?:ระบบ)?ทางเดินอาหาร", "GI bleeding", "-"),
 ("P2", "ติดเชื้อทางเดินปัสสาวะ→UTI", r"(?:การ)?ติดเชื้อ(?:ใน)?(?:ระบบ)?ทางเดินปัสสาวะ", "UTI", "-"),
 # P3 เขียนอ้อม / ภาษาชาวบ้าน
 ("P3", "มะเร็งX→ก้อนเนื้อร้ายที่X", rf"มะเร็ง(?:ที่|ของ)?({ORG_TH})", r"ก้อนเนื้อร้ายที่\1", "-"),
 ("P3", "ปอดอักเสบ→เชื้อลงปอด", r"ปอดอักเสบ|ปอดบวม(?!น้ำ)|ปอดติดเชื้อ|ติดเชื้อ(?:ใน|ที่)ปอด", "เชื้อลงปอด", "-"),
 ("P3", "ติดเชื้อในกระแสเลือด→เชื้อโรคเข้ากระแสเลือด", r"ติดเชื้อ(?:ใน)?กระแส(?:เลือด|โลหิต)|(?:เลือด|โลหิต)เป็นพิษ", "เชื้อโรคเข้ากระแสเลือด", "-"),
 ("P3", "เลือดออกในสมอง→เส้นเลือดในหัวแตก", r"เลือดออกในสมอง|(?:เส้น|หลอด)เลือด(?:ใน)?สมองแตก", "เส้นเลือดในหัวแตก", "-"),
 ("P3", "สมองขาดเลือด→เลือดไปเลี้ยงสมองไม่พอ", r"(?:หลอด|เส้น)เลือด(?:ใน)?สมอง(?:ตีบ(?:ตัน)?|อุดตัน)|สมองขาดเลือด", "เลือดไปเลี้ยงสมองไม่พอ", "-"),
 ("P3", "หัวใจล้มเหลว→หัวใจทำงานไม่ไหว", r"(?:ภาวะ)?หัวใจ(?:ล้มเหลว|วาย)", "หัวใจทำงานไม่ไหว", "-"),
 ("P3", "ไตวายระยะสุดท้าย→ไตไม่ทำงานต้องฟอกไต", r"(?:ภาวะ)?ไต(?:วาย)?(?:เรื้อรัง)?ระยะสุดท้าย", "ไตไม่ทำงานต้องฟอกไต", "-"),
 ("P3", "ไตวายเรื้อรัง→ไตเสื่อมเรื้อรัง", r"(?:ภาวะ)?ไตวายเรื้อรัง|(?:โรค)?ไตเรื้อรัง", "ไตเสื่อมเรื้อรัง", "-"),
 ("P3", "ความดันโลหิตสูง→โรคความดัน", r"(?:โรค)?ความดัน(?:โลหิต)?สูง", "โรคความดัน", "-"),
 ("P3", "ชราภาพ→สิ้นอายุขัย", r"ชราภาพ|วัยชรา|แก่ชรา", "สิ้นอายุขัย", "-"),
 ("P3", "ผูกคอตาย→ใช้เชือกรัดคอตัวเอง", r"(?:ผูก|แขวน)คอ(?:ตาย|ตัวเอง|ตนเอง)*", "ใช้เชือกรัดคอตัวเอง", "-"),
 ("P3", "ท้องเสีย→ถ่ายเหลวไม่หยุด", r"ท้องเสีย|ท้องร่วง", "ถ่ายเหลวไม่หยุด", "-"),
 ("P3", "สำลักอาหาร→กินข้าวแล้วติดคอ", r"สำลักอาหาร|อาหารติดคอ", "กินข้าวแล้วติดคอ", "-"),
 ("P3", "พิษสุราเรื้อรัง→ดื่มเหล้าจัดมานาน", r"พิษสุราเรื้อรัง|(?:ติด|ดื่ม)สุรา(?:เรื้อรัง)?|สุราเรื้อรัง", "ดื่มเหล้าจัดมานาน", "-"),
 ("P3", "เลือดออกทางเดินอาหาร→เลือดออกในกระเพาะลำไส้", r"(?:ภาวะ)?เลือดออกใน(?:ระบบ)?ทางเดินอาหาร", "เลือดออกในกระเพาะลำไส้", "-"),
]
SWAP = {"กล้ามเนื้อหัวใจตายเฉียบพลัน": "กล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน", "กล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน": "กล้ามเนื้อหัวใจตายเฉียบพลัน",
        "น้ำท่วมปอด": "ปอดบวมน้ำ", "ปอดบวมน้ำ": "น้ำท่วมปอด", "ผูกคอ": "แขวนคอ", "แขวนคอ": "ผูกคอ",
        "ท้องเสีย": "ท้องร่วง", "ท้องร่วง": "ท้องเสีย", "ชราภาพ": "วัยชรา", "วัยชรา": "ชราภาพ", "แก่ชรา": "ชราภาพ"}
def swap(m):
    w = m.group(0)
    if w in SWAP: return SWAP[w]
    return "มอเตอร์ไซค์" if "จักรยานยนต์" in w else "รถจักรยานยนต์"
COMPILED = [(c, n, re.compile(p), r if r is not None else swap, lx) for c, n, p, r, lx in RULES]

def perturb(t, cat):
    """ใช้กฎแรกของหมวดที่ตรงกับข้อความ แทนทุกตำแหน่งที่ตรง คืน (ข้อความใหม่, ชื่อกฎ)"""
    for c, n, pat, rep, lx in COMPILED:
        if c != cat or not pat.search(t): continue
        if cat == "P2" and isinstance(rep, str): rep = f" {rep.strip()} "   # คำอังกฤษเว้นวรรคแบบที่แพทย์เขียน
        new = pat.sub(rep, t)
        if new != t: return re.sub(r"\s+", " ", new).strip(), n
    return None, None

if __name__ == "__main__":
    import keras
    import config, preprocess as pp, retrieval as R, gold, evaluate as ev
    MOD, OUT = config.MODELS, config.REPORTS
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

    def predict(raws):
        P = [pp.preprocess(r) for r in raws]
        df = pd.DataFrame({"text": [p["text"] for p in P], "underlying": [p["underlying"] for p in P],
                           "tokens": [" ".join(p["tokens"]) for p in P]})
        b5, _ = icd.search_prepared(df["underlying"].tolist(), df["text"].tolist(), k3=10)
        ch = (df["underlying"].fillna("") + " | " + df["text"].fillna("")).tolist()
        X = sp.hstack([d1_tf["char_vec"].transform(ch), d1_tf["word_vec"].transform(df["tokens"])]).tocsr()
        pc = D1.predict(X, batch_size=1024, verbose=0); p3 = D1c3.predict(X, batch_size=1024, verbose=0)
        return {"B5": {"ch": np.array([code2ch.get(r[0], "none") if r else "none" for r in b5]),
                       "top": [r[0] if r else "" for r in b5], "rank": b5},
                "D1": {"ch": np.array([CH[j] for j in pc.argmax(1)]),
                       "top": [CODES[j] for j in p3.argmax(1)],
                       "rank": [[CODES[j] for j in row] for row in np.argsort(-p3, axis=1)[:, :10]]}}

    raw = TE["raw"].fillna("").astype(str).tolist()
    g3, gch = TE["code3"].tolist(), TE["chapter"].values
    O = predict(raw)
    print("ต้นฉบับ  B5 R@1 %.4f  D1 R@1 %.4f" % (R.recall_at_k(g3, O["B5"]["rank"], 1), R.recall_at_k(g3, O["D1"]["rank"], 1)))
    NAMES = {"P1": "P1 คำพ้องความหมาย", "P2": "P2 ตัวย่อ/ภาษาอังกฤษ", "P3": "P3 เขียนอ้อม/ภาษาชาวบ้าน"}
    ex = []
    for cat in NAMES:
        for i, t in enumerate(raw):
            new, rule = perturb(t, cat)
            if new: ex.append({"หมวด": cat, "กฎ": rule, "i": i, "id": TE["id"][i], "ต้นฉบับ": t, "ดัดแปลง": new, "รหัสอ้างอิง": g3[i]})
    EX = pd.DataFrame(ex)
    Pn = predict(EX["ดัดแปลง"].tolist())
    for m in ("B5", "D1"):
        EX[f"{m}_เดิม"] = [O[m]["top"][i] for i in EX["i"]]; EX[f"{m}_ใหม่"] = Pn[m]["top"]
        EX[f"{m}_หมวดเดิม"] = [O[m]["ch"][i] for i in EX["i"]]; EX[f"{m}_หมวดใหม่"] = Pn[m]["ch"]
        EX[f"{m}_R5ใหม่"] = [g in r[:5] for g, r in zip(EX["รหัสอ้างอิง"], Pn[m]["rank"])]
        EX[f"{m}_R5เดิม"] = [g3[i] in O[m]["rank"][i][:5] for i in EX["i"]]
    EX["หมวดอ้างอิง"] = [gch[i] for i in EX["i"]]
    LX = {n: lx for _, n, _, _, lx in RULES}; EX["อยู่ใน_lexicon"] = EX["กฎ"].map(LX)

    def summarize(df, keys):
        rows = []
        for k, s in df.groupby(keys, sort=False):
            for m in ("B5", "D1"):
                o = s[f"{m}_เดิม"] == s["รหัสอ้างอิง"]; n = s[f"{m}_ใหม่"] == s["รหัสอ้างอิง"]
                b_, c_ = int((o & ~n).sum()), int((~o & n).sum())
                rows.append({**dict(zip(keys if isinstance(keys, list) else [keys], k if isinstance(k, tuple) else (k,))),
                             "โมเดล": m, "n": len(s), "R@1_เดิม": o.mean(), "R@1_ใหม่": n.mean(),
                             "R@5_เดิม": s[f"{m}_R5เดิม"].mean(), "R@5_ใหม่": s[f"{m}_R5ใหม่"].mean(),
                             "acc_หมวด_เดิม": (s[f"{m}_หมวดเดิม"] == s["หมวดอ้างอิง"]).mean(),
                             "acc_หมวด_ใหม่": (s[f"{m}_หมวดใหม่"] == s["หมวดอ้างอิง"]).mean(),
                             "รหัสอันดับ1เหมือนเดิม": (s[f"{m}_เดิม"] == s[f"{m}_ใหม่"]).mean(),
                             "ถูกเป็นผิด": b_, "ผิดเป็นถูก": c_,
                             "p_McNemar": binomtest(min(b_, c_), b_ + c_, 0.5).pvalue if b_ + c_ else 1.0})
        return pd.DataFrame(rows)
    S = summarize(EX, ["หมวด"]); S["หมวด"] = S["หมวด"].map(NAMES)
    SR = summarize(EX, ["หมวด", "กฎ", "อยู่ใน_lexicon"])
    SL = summarize(EX[EX["หมวด"] == "P2"], ["อยู่ใน_lexicon"])
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)
    print(S.round(3).to_string(index=False)); print(SL.round(3).to_string(index=False)); print(SR.round(3).to_string(index=False))
    S.to_csv(f"{OUT}/robustness_paraphrase.csv", index=False, encoding="utf-8-sig")
    SR.to_csv(f"{OUT}/robustness_paraphrase_by_rule.csv", index=False, encoding="utf-8-sig")
    EX.drop(columns=["i"]).to_csv(f"{OUT}/robustness_paraphrase_examples.csv", index=False, encoding="utf-8-sig")
