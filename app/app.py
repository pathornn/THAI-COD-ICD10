"""เว็บแอป: ให้รหัส ICD-10 จากสาเหตุการตายภาษาไทย (M8.4)

รัน:  streamlit run app/app.py
ต้องมีโมเดลจาก 04–08 ในโฟลเดอร์ models/ บน Google Drive (หา path อัตโนมัติจาก src/config.py
หรือกำหนดเองด้วย env THAI_COD_DRIVE_ROOT)

ระบบนี้ **ช่วยแนะนำ** เท่านั้น ไม่ใช่การให้รหัสที่ใช้เบิกจ่ายจริง
"""

from __future__ import annotations

import os

# macOS: ต้อง import tensorflow ก่อน pandas/streamlit (pyarrow) ไม่งั้น abseil ชนกัน → ค้างที่ mutex.cc Lock blocking
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402,F401

import html  # noqa: E402
import io  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config  # noqa: E402

st.set_page_config(page_title="Thai COD → ICD-10", page_icon="🩺", layout="wide")


@st.cache_resource(show_spinner="กำลังโหลดโมเดล…")
def load_pipeline():
    from predict import CodingPipeline
    return CodingPipeline()


def bar(p: float) -> str:
    return f"{p:.0%}"


def highlight(text: str, span: str) -> str:
    """ไฮไลต์สาเหตุพื้นฐานในข้อความ"""
    t, s = html.escape(text), html.escape(span or "")
    if s and s in t:
        return t.replace(s, f"<mark style='background:#ffe08a;padding:0 2px'>{s}</mark>", 1)
    return t


def attention_html(pairs) -> str:
    if not pairs:
        return ""
    m = max(a for _, a in pairs) or 1
    cells = "".join(f"<span style='background:rgba(214,39,40,{a / m:.2f});padding:4px 6px;margin:2px;border-radius:4px;"
                    f"display:inline-block;color:{'white' if a / m > .6 else 'black'}'>{html.escape(w)}<br>"
                    f"<small>{a:.2f}</small></span>" for w, a in pairs)
    return f"<div style='font-size:1.1rem;line-height:2.4'>{cells}</div>"


st.title("🩺 สาเหตุการตาย → ICD-10")
st.caption("ระบบช่วยแนะนำรหัสจากข้อความอิสระภาษาไทย · ผลเป็นคำแนะนำ ต้องให้ผู้ให้รหัสตรวจก่อนใช้จริง")

try:
    pipe = load_pipeline()
except Exception as e:                                   # ยังไม่มีโมเดล → บอกวิธีแก้
    st.error(f"โหลดโมเดลไม่สำเร็จ: {type(e).__name__}: {e}\n\nรัน notebook 04–08 ให้ครบก่อน (08 สร้าง `d1_code3.keras`, `illdef.joblib`, `selective.json`)")
    st.stop()

EXAMPLES = ["ผู้ตายเสียชีวิตจากติดเชื้อในกระแสเลือดจากปอดอักเสบ", "ตับฉีกขาดรุนแรงร่วมกับกระดูกใบหน้าหักจากอุบัติเหตุจราจร",
            "หัวใจล้มเหลว", "มะเร็งตับระยะสุดท้าย", "จมน้ำ", "ไตวายเรื้อรังจากเบาหวาน"]

tab_code, tab_explain, tab_dict, tab_spell, tab_batch = st.tabs(["ให้รหัส", "อธิบาย", "ค้นหาพจนานุกรม", "ตรวจคำ / เติมคำ", "Batch"])

# ------------------------------------------------------------------ ให้รหัส
with tab_code:
    def _use_example():
        if st.session_state["ex"] != "(พิมพ์เอง)":
            st.session_state["text"] = st.session_state["ex"]
    st.selectbox("ตัวอย่าง", ["(พิมพ์เอง)"] + EXAMPLES, key="ex", on_change=_use_example)
    text = st.text_area("สาเหตุการตาย", height=80, key="text", placeholder="เช่น ไตวายเรื้อรังจากเบาหวาน")
    if text.strip():
        r = pipe.predict([text])[0]
        st.session_state["last"] = (text, r)
        c1, c2, c3 = st.columns([1.2, 1, 1])
        c1.metric("Chapter", f"{r['chapter']}", f"ความมั่นใจ {bar(r['chapter_prob'])}", delta_color="off")
        c1.caption(r["chapter_title"])
        c2.metric("รหัส 3 หลักอันดับ 1", r["code3"], f"{bar(r['code3_prob'])}", delta_color="off")
        c2.caption(r["top"][0]["name"])
        if r["ill_defined"]:
            c3.error(f"⚠️ ill-defined ({r['ill_defined_prob']:.0%}) — ข้อความอาจเป็นแค่กลไกการตาย / ไม่ทราบสาเหตุ")
        elif r["needs_review"]:
            c3.warning("ต้องให้คนตรวจ: ความมั่นใจต่ำกว่าเกณฑ์ (precision ≥ 95%)")
        else:
            c3.success("ให้รหัสอัตโนมัติได้ (chapter) — ความมั่นใจถึงเกณฑ์")
        st.markdown("**สาเหตุพื้นฐาน** (ไฮไลต์): " + highlight(r["clean"], r["underlying"]), unsafe_allow_html=True)
        if r["embedded_code"]:
            st.caption(f"พบรหัสในข้อความ: {r['embedded_code']}")
        left, right = st.columns(2)
        left.markdown("**Top-5 รหัส 3 หลัก (D1)**")
        left.dataframe(pd.DataFrame([{"รหัส": t["code3"], "ชื่อ": t["name"], "ความน่าจะเป็น": round(t["prob"], 3)} for t in r["top"]]),
                       hide_index=True, width="stretch")
        right.markdown("**รหัส 4 หลักที่ใกล้ที่สุดจากพจนานุกรม (B5)**")
        right.dataframe(pd.DataFrame([{"รหัส": c["code"], "ชื่อ": c["name"], "คะแนน": round(c["score"], 3)} for c in r["b5_code4"]]),
                        hide_index=True, width="stretch")

# ------------------------------------------------------------------ อธิบาย
with tab_explain:
    text, r = st.session_state.get("last", (None, None))
    if not text:
        st.info("พิมพ์ข้อความในแท็บ “ให้รหัส” ก่อน")
    else:
        st.markdown(f"ข้อความ: **{html.escape(text)}** → chapter **{r['chapter']}**, รหัส **{r['code3']}**")
        st.markdown("**Attention ของ BiLSTM (S4, 07):** คำที่โมเดลให้น้ำหนักตอนทาย chapter")
        st.markdown(attention_html(pipe.attention(text)) or "_ไม่มีโมเดล S4_", unsafe_allow_html=True)
        code = st.selectbox("ดูน้ำหนักของ Logistic Regression (E4, 05) ที่ดันรหัสนี้", [t["code3"] for t in r["top"]])
        contrib = pipe.lr_contrib(text, code)
        if contrib:
            st.bar_chart(pd.DataFrame(contrib, columns=["feature", "น้ำหนัก × TF-IDF"]).set_index("feature"), horizontal=True)
        else:
            st.caption("รหัสนี้ไม่อยู่ในคลาสของ E4 หรือไม่มีไฟล์ lr_tfidf.joblib")

# ------------------------------------------------------------------ ค้นหาพจนานุกรม
with tab_dict:
    q = st.text_input("ชื่อโรค / ภาวะ", value="เส้นเลือดในสมองแตก", key="q")
    if q.strip():
        st.dataframe(pipe.search_dictionary(q, k=10), hide_index=True, width="stretch")
        st.caption("ค้นด้วย TF-IDF ตัวอักษร (B5 จาก 04) บนชื่อโรคไทย + คำพ้อง + กฎการให้รหัส")

# ------------------------------------------------------------------ ตรวจคำ / เติมคำ
with tab_spell:
    s = pipe.spell
    if s is None:
        st.info("ไม่มี models/word_lm.pkl (จาก 03)")
    else:
        sc, lm = s
        t = st.text_input("ข้อความที่อาจสะกดผิด", value="หังใจวายเฉียบพลัน", key="sp")
        if t.strip():
            import preprocess as pp
            toks = pp.tokenize(pp.clean_text(t))
            fixed, changes = sc.correct_tokens(toks)
            st.markdown(f"**แก้แล้ว:** {''.join(fixed)}")
            if changes:
                st.dataframe(pd.DataFrame(changes, columns=["เดิม", "แก้เป็น", "ระยะแก้ไข"]), hide_index=True)
            else:
                st.caption("ไม่พบคำที่น่าจะผิด")
        st.divider()
        ctx = st.text_input("พิมพ์ต้นข้อความ แล้วดูคำถัดไปที่น่าจะตามมา", value="ติดเชื้อในกระแส", key="ac")
        if ctx.strip():
            import preprocess as pp
            nxt = [(w, p) for w, p in lm.top_next(pp.tokenize(pp.clean_text(ctx)), k=30) if sc.candidates.get(w, 0) >= 200 and len(w) >= 3][:5]   # ตัดคำเศษ / </s>
            st.dataframe(pd.DataFrame([{"คำถัดไป": w, "ความน่าจะเป็น": round(p, 3)} for w, p in nxt]), hide_index=True)
            comp = lm.complete(pp.tokenize(pp.clean_text(ctx)), max_words=4)
            st.markdown("**เติมต่อ:** " + " · ".join(ctx + "".join(w) for w, _ in comp[:3]))

# ------------------------------------------------------------------ Batch
with tab_batch:
    up = st.file_uploader("อัปโหลด CSV / Excel ที่มีคอลัมน์ข้อความ", type=["csv", "xlsx"])
    if up is not None:
        df = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
        col = st.selectbox("คอลัมน์ข้อความ", df.columns, index=0)
        if st.button("ให้รหัสทั้งไฟล์", type="primary"):
            with st.spinner(f"กำลังให้รหัส {len(df):,} ข้อความ…"):
                res = pipe.predict_df(df[col].fillna("").astype(str).tolist())
            out = pd.concat([df.reset_index(drop=True), res.drop(columns=["text"])], axis=1)
            n_rev = int(out["needs_review"].sum())
            st.success(f"เสร็จ {len(out):,} ข้อความ · ให้รหัส chapter อัตโนมัติได้ {len(out) - n_rev:,} ({1 - n_rev / len(out):.0%}) · "
                       f"ต้องให้คนตรวจ {n_rev:,}")
            st.dataframe(out.head(200), width="stretch")
            buf = io.BytesIO(); out.to_csv(buf, index=False, encoding="utf-8-sig")
            st.download_button("ดาวน์โหลดผล (CSV)", buf.getvalue(), file_name="icd10_coded.csv", mime="text/csv")
