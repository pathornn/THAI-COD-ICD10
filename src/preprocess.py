"""
preprocess: ทำความสะอาดและเตรียมข้อความสาเหตุการตายภาษาไทย (M1)

ทุกโมดูลต้องเรียกฟังก์ชันจากไฟล์นี้ เพื่อให้ข้อความถูกเตรียมเหมือนกันตั้งแต่ฝึกจนใช้งานจริง

ลำดับขั้น (preprocess):
    clean_text → normalize_medical (แก้คำผิด + ขยายตัวย่อ) → strip_reported → strip_hedge / filler
    → split_causes (แยกหลายสาเหตุ + บทบาท) → tokenize

พจนานุกรมอยู่ที่ lexicon/ ใน repo (spelling.csv, abbrev.csv, medical_words.txt, synonyms.csv)

v1.3: แยกรหัส ICD ที่ฝังในข้อความออกเป็น embedded_code, เพิ่มกฎคำผิด 60+ กฎจาก EDA (02),
      ธง has_history, is_unknown รวม "ไม่ปรากฏ", ตารางคำพ้อง (synonyms.csv) สำหรับจับคู่กับพจนานุกรม ICD
      → to_dict_terms(), dict_key(), คอลัมน์ underlying_dict_key
v1.4: เพิ่มคู่คำผิด 132 คู่ที่ LM (03) ค้นพบ + กฎ regex 10 กฎ, ศัพท์แพทย์ใน custom dict (เช่น ช่องอก ที่เคยถูกตัดเป็น ช่อ+งอก),
      คำพ้องสำหรับ key ที่เหลือคำเดียว (จราจร, สุรา), ตัดคำบอกความรุนแรง (รุนแรง, มาก) ก่อนจับคู่กับพจนานุกรม
"""

from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from pythainlp.corpus import thai_stopwords, thai_words
from pythainlp.tokenize import Tokenizer
from pythainlp.util import normalize as th_normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

# เปลี่ยนเลขนี้ทุกครั้งที่แก้กฎ preprocessing → notebook 01 จะรันทั้ง corpus ใหม่ให้อัตโนมัติ
VERSION = "1.4"

# --------------------------------------------------------------------------- #
# รูปแบบคงที่
# --------------------------------------------------------------------------- #
ZERO_WIDTH = re.compile(r"[​-‏⁠﻿]")
QUOTES = re.compile(r"[\"'“”‘’`´]")
BRACKETS = re.compile(r"[()\[\]{}]")
EDGE_PUNCT = re.compile(r"^[\s\-–—_*.,;:/\\|+=~]+|[\s\-–—_*.,;:/\\|+=~]+$")
MULTI_SPACE = re.compile(r"\s+")
THAI = re.compile(r"[ก-๙]")
ENGLISH = re.compile(r"[A-Za-z]{2,}")

# ข้อความที่ผู้แจ้ง (ไม่ใช่แพทย์) เป็นคนบอกสาเหตุ: ตัดวลีออก แต่เก็บธง is_reported
REPORTED = re.compile(
    r"(?:สาเหตุการตาย)?\s*(?:ตาม)?(?:ที่)?(?:ได้)?(?:รับแจ้ง|ทราบ)\s*จาก\s*(?:ผู้แจ้ง|ญาติ)(?:การตาย)?"
    r"(?:\s*และ\s*\S+)?\s*(?:ว่า)?\s*(?:ตายด้วย|เสียชีวิตด้วย|ตายจาก|เสียชีวิตจาก)?\s*:?\s*"
    r"|(?:ผู้แจ้ง|ญาติ)แจ้งว่า\s*"
)

# คำนำหน้าที่แสดงความไม่แน่ใจ (ตัดออก แต่เก็บธง is_hedged)
HEDGE = re.compile(
    r"^(?:ผู้ตาย|ผู้เสียชีวิต)?\s*(?:"
    r"สันนิษฐาน(?:ว่า)?|น่าจะ(?:เป็น)?|คาดว่า(?:จะ)?(?:เป็น)?|สงสัย(?:ว่า)?(?:เป็น)?|อาจ(?:จะ)?(?:เป็น)?"
    r")\s*"
)
# คำฟุ่มเฟือยที่หัว/ท้ายข้อความ (ไม่มีผลต่อรหัส)
LEAD_FILLER = re.compile(r"^(?:ผู้ตาย|ผู้เสียชีวิต)?\s*(?:เสียชีวิต|ตาย)(?:ด้วย|จาก|เนื่องจาก|เพราะ|โดย)\s*")
# ตัวเชื่อมเชิงเหตุที่หัวข้อความ ("เกิดจาก…", "มาจาก…") ไม่มีภาวะข้างหน้า → ตัดทิ้ง ให้เหลือแต่สาเหตุ
LEAD_CONN = re.compile(r"^(?:ที่|ซึ่ง)?(?:มี)?(?:สาเหตุ)?(?:อัน)?(?:เกิด(?:มา)?จาก|สืบเนื่อง(?:มา)?จาก|เนื่อง(?:มา)?จาก|(?:เป็น)?ผล(?:มา)?จาก|มาจาก|ด้วยสาเหตุ(?:จาก)?|จาก)\s*")
TRAIL_FILLER = re.compile(r"\s*(?:(?:อัน)?(?:จน)?(?:ทำให้|เป็นเหตุให้|เป็นสาเหตุให้|เป็นสาเหตุของ(?:การ)?|เป็นผลให้|ส่งผลให้|มีผลทำให้|นำไปสู่(?:การ)?)|จน)?"
                          r"(?:เสียชีวิต|ถึงแก่ความตาย|ถึงแก่กรรม)\s*$")

# ตัวเชื่อมเชิงเหตุ: "A <ตัวเชื่อม> B" → A เกิดจาก B (B ใกล้สาเหตุพื้นฐานกว่า)
# (เรียงคำยาวก่อนคำสั้น เพราะ regex เลือกตัวแรกที่ตรง)
CAUSE_BACK = (r"อันเนื่องมาจาก|อันเนื่องจาก|สืบเนื่องมาจาก|สืบเนื่องจาก|เนื่องมาจาก|เนื่องจาก"
              r"|มีสาเหตุมาจาก|มีสาเหตุจาก|สาเหตุมาจาก|สาเหตุจาก|ด้วยสาเหตุจาก"
              r"|เป็นผลมาจาก|เป็นผลจาก|อันผลจาก|ผลมาจาก|ผลจาก|เกิดจาก"
              r"|ภายหลังจาก|หลังจาก|ตามหลัง|จาก|due to|secondary to|caused by|because of")
# ไม่ใส่ "เพราะ" และ "มีภาวะแทรกซ้อน" เพราะอยู่ในชื่อโรคของพจนานุกรม ICD เอง
# (เนื้อสมองตายเพราะขาดเลือด, เบาหวาน…ที่มีภาวะแทรกซ้อนทางไต) และ "กระเพราะ" ที่สะกดผิดบ่อย
# ตัวเชื่อมย้อนทิศ: "A <ตัวเชื่อม> B" → A ทำให้เกิด B (A ใกล้สาเหตุพื้นฐานกว่า)
CAUSE_FWD = (r"(?:อัน)?(?:จน)?(?:นำไปสู่|นำมาสู่|ก่อให้เกิด|เป็นเหตุให้(?:เกิด)?|เป็นสาเหตุให้(?:เกิด)?|เป็นสาเหตุของ"
             r"|เป็นผลให้(?:เกิด)?|ส่งผลทำให้|ส่งผลให้|ส่งผลต่อ|มีผลทำให้|ทำให้เกิด|ทำให้)"
             r"|จนเกิด|(?:มี)?(?:ภาวะ)?แทรกซ้อนด้วย|ตาม(?:มา)?ด้วย"
             r"|leading to|resulting in|complicated by")
CAUSAL = re.compile(rf"\s*({CAUSE_BACK}|{CAUSE_FWD})\s*")
FWD_RE = re.compile(rf"(?:{CAUSE_FWD})")

# "จาก" เชิงสถานที่ (from) ไม่ใช่เชิงเหตุ: ตกจากที่สูง, พลัดตกจากรถ, เลือดออกจากจมูก
SPATIAL_PLACES = (r"ที่|ต้น|หลังคา|ท้ายรถ|รถ|อาคาร|ตึก|บันได|เตียง|นั่งร้าน|สะพาน|ชั้น|ระเบียง|เสา|เก้าอี้|เปล"
                  r"|หน้าผา|ภูเขา|เขา|บ้าน|เรือ|จักรยาน|มอเตอร์ไซค์|เครื่อง|ปั้นจั่น|บ่อ|คาน|ตลิ่ง|กำแพง|รั้ว"
                  r"|หน้าต่าง|โครง|ลิฟต์|หลัง|ยอด|ปลาย|เนิน|ถัง|รถไฟ|ราว|แคร่|ห้าง|ป้าย|ทาง"
                  r"|จมูก|ปาก|หู|ทวาร|ช่องคลอด|แผล|ตา|ร่างกาย|ทางเดินอาหาร|กระเพาะ|ลำไส้|ปอด")
# สถานที่ที่ไม่ใช่สาเหตุ → "จาก" หน้าคำเหล่านี้เป็นเชิงสถานที่เสมอ ไม่ว่ากริยาข้างหน้าคืออะไร
# (กระโดดจากที่สูง = มักเป็นการฆ่าตัวตาย X80 ถ้าแยกผิดจะเสียข้อมูลเจตนา)
# ไม่รวม ต้นไม้/ตึก/เสา ฯลฯ เพราะอาจเป็นสาเหตุจริง ("บาดเจ็บจากต้นไม้ล้มทับ")
SPATIAL_ALWAYS = r"ที่สูง|หลังคา|นั่งร้าน|ดาดฟ้า|หน้าผา|ระเบียง|ชั้น\s*\d"
SPATIAL_FROM = re.compile(
    rf"((?:พลัด|ลื่น|ล้ม)?(?:ตก|หล่น|ร่วง|กระเด็น|ไหล|ออก|ทะลัก|กระโดด|โดด|หกล้ม|ไถล)(?:ลง)?(?:มา|ไป)?\s*)จาก"
    rf"(?=\s*(?:{SPATIAL_PLACES}))"
    rf"|()จาก(?=\s*(?:{SPATIAL_ALWAYS}))"
)
# "ที่ทำให้" = ส่วนขยายนาม (ไวรัสที่ทำให้ภูมิต่ำ) ไม่ใช่ตัวเชื่อมเชิงเหตุ
RELATIVE_FWD = re.compile(r"(ที่|ซึ่ง)(ทำให้|ส่งผลให้)")
_MASK = {"จาก": "", "ทำให้": "", "ส่งผลให้": ""}
_UNMASK = {v: k for k, v in _MASK.items()}
# เศษคำค้างท้าย segment
# คำสั้นที่อาจเป็นท้ายคำอื่น (จน ← ออกซิเจน, ของ, กับ) ตัดเฉพาะเมื่อมีช่องว่างนำหน้า
TRAIL_JUNK = re.compile(r"(?:\s+(?:ที่|ซึ่ง|โดย|และ|จน|ของ|กับ|ด้วย)|อันเป็นผล|เป็นผล|(?<!พื้น)ที่|ซึ่ง|โดย)$")
# คำนำหน้าที่ไม่เปลี่ยนความหมาย ใช้ทำ key สำหรับจัดกลุ่ม (ไม่แตะ text ที่ส่งเข้าโมเดล)
KEY_PREFIX = re.compile(r"^(?:โรค|ภาวะ|สภาวะ|อาการ|การ|มี|เป็น|เกิด|ได้รับ)+")
# ตัวคั่นรายการ (ภาวะที่เกิดร่วมกัน)
LIST_SEP = re.compile(r"\s*(?:,|，|;|\+|/|และ|ร่วมกับ|ร่วม|กับ(?=ภาวะ|โรค))\s*")

# กลไกการตาย (mode of dying) และข้อความไม่ทราบสาเหตุ
MECHANISM = re.compile(
    r"หัวใจหยุดเต้น|หัวใจล้มเหลว|หัวใจวาย|หยุดหายใจ|หายใจล้มเหลว|ระบบหายใจล้มเหลว"
    r"|ไหลเวียน(?:โลหิต)?ล้มเหลว|อวัยวะ(?:หลายระบบ)?ล้มเหลว|ช็อก|หัวใจและปอดล้มเหลว"
)
UNKNOWN = re.compile(r"ไม่ทราบ|ไม่ระบุ(?!รายละเอียด|ชนิด|ตำแหน่ง)|ไม่แน่ชัด|ไม่ชัดเจน|ไม่ปรากฏ|มิปรากฏ|ดูบันทึก|รอผล|รอชันสูตร")
HISTORY = re.compile(r"โรคประจำตัว|ประวัติ")

# รหัส ICD ที่แพทย์พิมพ์มาในข้อความ เช่น "(I50.9)", "K 56.6", "J18.9" (ไม่จับ COVID-19, วิตามิน B12)
EMBEDDED_CODE = re.compile(
    r"\(?\s*(?<![A-Za-z0-9])(?<!วิตามิน)(?<!วิตามิน )([A-Za-z])\s?(\d{2})(?:\s?\.\s?(\d{1,2}))?(?![\dA-Za-z])\s*\)?")

# ชื่อโรคในพจนานุกรมมีวลีมาตรฐานที่แพทย์ไม่เขียน → ตัดออกก่อนจับคู่
DICT_BOILER = re.compile(
    r"สถานที่ไม่ระบุรายละเอียด|(?:แบบ)?อื่น(?:\s*และ)?\s*ที่ไม่ระบุรายละเอียด|ที่ไม่ระบุ(?:รายละเอียด|ชนิด(?:เซลล์)?|ตำแหน่ง|บริเวณของร่างกาย)?"
    r"|ไม่ระบุ(?:รายละเอียด|ชนิด|ตำแหน่ง|ระดับ|ส่วน|เชื้อต้นเหตุ)|มิได้จำแนกไว้ที่ใด|ไม่มีภาวะแทรกซ้อน|ไม่ว่าผู้ใด")
# คำบอกความรุนแรงไม่เปลี่ยนรหัส ICD → ตัดก่อนจับคู่ (เก็บ เฉียบพลัน / เรื้อรัง ไว้ เพราะเปลี่ยนรหัส เช่น N17 กับ N18)
SEVERITY = re.compile(r"(?:อย่าง|ขั้น|ระดับ|ชนิด)?รุนแรง(?:มาก)?|สาหัส|(?:ปริมาณ|จำนวน)มาก|มาก$")
DICT_FIX = [(re.compile(r"การล้อม(?=บนพื้น)"), "การล้ม")]   # คำผิดในพจนานุกรมเอง (W01)
SENILITY = re.compile(r"ชราภาพ|ชรา|วัยชรา|แก่ชรา")

# stopwords: ตัดคำทั่วไป แต่เก็บคำที่บอกโครงสร้างสาเหตุ/ความหมายทางการแพทย์
KEEP_WORDS = {"จาก", "เนื่องจาก", "ไม่", "ร่วม", "ทำให้", "ใน", "หลัง", "มาก", "น้อย", "ระยะ", "ถูก"}
STOPWORDS = frozenset(thai_stopwords()) - KEEP_WORDS


# --------------------------------------------------------------------------- #
# พจนานุกรม
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def load_lexicon(lex_dir: str | None = None) -> dict:
    d = Path(lex_dir) if lex_dir else config.LEXICON
    sp = pd.read_csv(d / "spelling.csv", dtype=str).fillna("")
    ab = pd.read_csv(d / "abbrev.csv", dtype=str).fillna("")
    words = [w.strip() for w in (d / "medical_words.txt").read_text(encoding="utf-8").splitlines() if w.strip()]
    spelling = [(re.compile(p if r == "1" else re.escape(p)), rep)
                for p, rep, r in zip(sp["pattern"], sp["replacement"], sp["is_regex"])]
    abbrev = [(re.compile(p), rep) for p, rep in zip(ab["pattern"], ab["replacement"])]
    syn_path = d / "synonyms.csv"
    synonyms = []
    if syn_path.exists():
        sy = pd.read_csv(syn_path, dtype=str).fillna("")
        synonyms = [(re.compile(p), rep) for p, rep in zip(sy["pattern"], sy["replacement"])]
    return {"spelling": spelling, "abbrev": abbrev, "medical_words": words, "synonyms": synonyms}


@lru_cache(maxsize=4)
def get_tokenizer(engine: str = "newmm", custom: bool = True) -> Tokenizer:
    words = set(thai_words())
    if custom:
        words |= set(load_lexicon()["medical_words"])
    return Tokenizer(custom_dict=words, engine=engine, keep_whitespace=False)


# --------------------------------------------------------------------------- #
# ขั้นตอนย่อย
# --------------------------------------------------------------------------- #
def clean_text(t: str) -> str:
    """ลบอักขระที่ไม่ใช่เนื้อหา: zero-width, เครื่องหมายคำพูด, เครื่องหมายที่หัว/ท้าย, ช่องว่างซ้ำ
    และ normalize ลำดับสระ/วรรณยุกต์ (เช่น เเ → แ)"""
    t = "" if t is None else str(t)
    t = ZERO_WIDTH.sub("", t)
    t = QUOTES.sub(" ", t)
    t = BRACKETS.sub(" ", t)   # วงเล็บมักมีรายละเอียดสาเหตุ → เก็บเนื้อหา ทิ้งแค่วงเล็บ
    t = th_normalize(t)
    t = MULTI_SPACE.sub(" ", t)
    t = EDGE_PUNCT.sub("", t)
    return t.strip()


def fix_spelling(t: str) -> str:
    for pat, rep in load_lexicon()["spelling"]:
        t = pat.sub(rep, t)
    return t


def expand_abbrev(t: str) -> str:
    for pat, rep in load_lexicon()["abbrev"]:
        t = pat.sub(rep, t)
    return t


def normalize_medical(t: str) -> str:
    """แก้คำสะกดผิด → ขยายตัวย่อ → lowercase ภาษาอังกฤษที่เหลือ"""
    t = expand_abbrev(fix_spelling(t))
    t = re.sub(r"[A-Za-z]+", lambda m: m.group(0).lower(), t)
    return MULTI_SPACE.sub(" ", t).strip()


def extract_codes(t: str) -> tuple[str, str]:
    """ดึงรหัส ICD ที่ฝังในข้อความออก คืน (ข้อความที่ตัดรหัสแล้ว, รหัสแรกแบบไม่มีจุด เช่น "I509")
    รหัสนี้ใช้เป็น weak label ได้ (M5) แต่ต้องไม่อยู่ใน input ของโมเดล"""
    codes = []

    def _grab(m):
        codes.append((m.group(1).upper() + m.group(2) + (m.group(3) or "")))
        return " "

    new = EMBEDDED_CODE.sub(_grab, t)
    new = EDGE_PUNCT.sub("", MULTI_SPACE.sub(" ", new)).strip()
    return new, (codes[0] if codes else "")


def to_dict_terms(t: str) -> str:
    """แปลงคำที่แพทย์ใช้เป็นคำในพจนานุกรม ICD (synonyms.csv) ใช้ตอนจับคู่กับพจนานุกรมเท่านั้น
    ไม่ใช้เป็น input ของโมเดล เช่น "เส้นเลือดในสมองแตก" → "เลือดออกในสมอง", "มะเร็งปอด" → "เนื้องอกร้ายของปอด" """
    for pat, rep in load_lexicon()["synonyms"]:
        t = pat.sub(rep, t)
    return MULTI_SPACE.sub(" ", t).strip()


def dict_key(name: str) -> str:
    """key ของชื่อโรคทางการ ให้เทียบกับ underlying_dict_key ได้: แก้คำผิด → ตัดวลีมาตรฐาน → คำพ้อง → make_key"""
    t = clean_text(name)
    for pat, rep in DICT_FIX:
        t = pat.sub(rep, t)
    return _dict_side(normalize_medical(t))


def _dict_side(t: str) -> str:
    t = DICT_BOILER.sub(" ", t)
    t = SEVERITY.sub(" ", MULTI_SPACE.sub(" ", t).strip())
    return make_key(to_dict_terms(MULTI_SPACE.sub(" ", t).strip()))


def strip_reported(t: str) -> tuple[str, bool]:
    """ตัดวลี "ได้รับแจ้งจากผู้แจ้งว่า ..." คืน (ข้อความ, เป็นข้อความจากผู้แจ้งหรือไม่)"""
    new = REPORTED.sub(" ", t)
    new = EDGE_PUNCT.sub("", MULTI_SPACE.sub(" ", new)).strip()
    return new, new != t


def strip_hedge(t: str) -> tuple[str, bool]:
    """ตัดคำแสดงความไม่แน่ใจที่หัวข้อความ คืน (ข้อความ, เคยมี hedge หรือไม่)"""
    new = HEDGE.sub("", t, count=1)
    return new.strip(), new != t


def strip_filler(t: str) -> str:
    t = LEAD_FILLER.sub("", t, count=1)
    t = LEAD_CONN.sub("", t, count=1)
    t = TRAIL_FILLER.sub("", t, count=1)
    return EDGE_PUNCT.sub("", t).strip()


def split_causes(t: str, protect: bool = True) -> list[dict]:
    """แยกข้อความเป็นภาวะย่อย พร้อมบทบาทในลำดับเหตุ

    บทบาท:
      immediate     ภาวะที่อยู่ปลายลำดับ (สาเหตุโดยตรงของการตาย)
      intermediate  ภาวะกลางลำดับ
      underlying    ภาวะต้นลำดับ (ผู้สมัครสาเหตุพื้นฐาน)
      single        มีภาวะเดียว
      listed        หลายภาวะแบบรายการ ไม่มีตัวเชื่อมเชิงเหตุ
    """
    if not t:
        return []
    # ป้องกัน "จาก" เชิงสถานที่ และ "ที่ทำให้" ไม่ให้ถูกแยก (protect=False ใช้เทียบกับพฤติกรรมเดิมเท่านั้น)
    if protect:
        t = SPATIAL_FROM.sub(lambda m: (m.group(1) or "") + _MASK["จาก"], t)
        t = RELATIVE_FWD.sub(lambda m: m.group(1) + _MASK[m.group(2)], t)
    tokens = CAUSAL.split(t)
    parts, connectors = tokens[0::2], tokens[1::2]
    # สร้างลำดับ immediate → underlying
    chain = [parts[0]]
    for conn, nxt in zip(connectors, parts[1:]):
        if FWD_RE.fullmatch(conn):   # A ทำให้ B → B ใกล้การตายกว่า
            chain.insert(0, nxt)
        else:
            chain.append(nxt)
    chain = [_clean_seg(p) for p in chain]
    chain = [p for p in chain if p]
    if not chain:
        return []

    out = []
    for k, part in enumerate(chain):
        conds = [_clean_seg(c) for c in LIST_SEP.split(part)]
        conds = [c for c in conds if c]
        if len(chain) == 1:
            role = "single" if len(conds) == 1 else "listed"
        elif k == 0:
            role = "immediate"
        elif k == len(chain) - 1:
            role = "underlying"
        else:
            role = "intermediate"
        for c in conds:
            out.append({"text": c, "role": role, "level": k})
    return out


def _clean_seg(s: str) -> str:
    if not s:
        return ""
    for k, v in _UNMASK.items():
        s = s.replace(k, v)
    s = EDGE_PUNCT.sub("", s.strip())
    prev = None
    while prev != s:
        prev, s = s, TRAIL_JUNK.sub("", s).strip()
    return EDGE_PUNCT.sub("", s).strip()


def make_key(t: str) -> str:
    """key สำหรับจัดกลุ่มข้อความที่หมายถึงสิ่งเดียวกัน: ตัดคำนำหน้า (โรค/ภาวะ/การ…) และช่องว่าง
    เช่น "การจมน้ำ", "จมน้ำ" → "จมน้ำ" ; "โรคเบาหวาน", "เบาหวาน" → "เบาหวาน" """
    return MULTI_SPACE.sub("", KEY_PREFIX.sub("", (t or "").strip()))


def underlying_key(segments: list[dict], fallback: str = "") -> str:
    u = [make_key(s["text"]) for s in segments if s["role"] == "underlying"]
    u = [x for x in u if x]
    return "|".join(u) if u else make_key(fallback)


def underlying_dict_key(segments: list[dict], fallback: str = "") -> str:
    """เหมือน underlying_key แต่แปลงเป็นคำในพจนานุกรมก่อน (ใช้จับคู่กับ dict_key ของชื่อโรค)"""
    u = [_dict_side(s["text"]) for s in segments if s["role"] == "underlying"]
    u = [x for x in u if x]
    return "|".join(u) if u else _dict_side(fallback)


def underlying_text(segments: list[dict], fallback: str = "") -> str:
    """ข้อความผู้สมัครสาเหตุพื้นฐาน: ภาวะบทบาท underlying ถ้าไม่มีใช้ทั้งข้อความ"""
    u = [s["text"] for s in segments if s["role"] == "underlying"]
    return " ".join(u) if u else fallback


def tokenize(t: str, remove_stop: bool = False, engine: str = "newmm", custom: bool = True) -> list[str]:
    toks = [w for w in get_tokenizer(engine, custom).word_tokenize(t) if w.strip()]
    if remove_stop:
        toks = [w for w in toks if w not in STOPWORDS]
    return toks


# --------------------------------------------------------------------------- #
# รวมทุกขั้น
# --------------------------------------------------------------------------- #
def preprocess(t: str, do_tokenize: bool = True) -> dict:
    raw = "" if t is None else str(t)
    clean = clean_text(raw)
    no_code, code = extract_codes(clean)
    spelled = fix_spelling(no_code)
    norm = normalize_medical(no_code)
    text, reported = strip_reported(norm)
    text, hedged = strip_hedge(text)
    text = strip_filler(text)
    segs = split_causes(text)
    under = underlying_text(segs, fallback=text)
    out = {
        "clean": clean,
        "norm": norm,
        "text": text,
        "underlying": under,
        "underlying_key": underlying_key(segs, fallback=text),
        "text_key": make_key(text),
        "underlying_dict_key": underlying_dict_key(segs, fallback=text),
        "embedded_code": code,
        "segments": segs,
        "n_segments": len(segs),
        "chain_len": (max(s["level"] for s in segs) + 1) if segs else 0,
        "is_hedged": hedged,
        "is_reported": reported,
        "has_mechanism": bool(MECHANISM.search(text)),
        "is_unknown": bool(UNKNOWN.search(text)),
        "is_senility": bool(SENILITY.search(text)),
        "has_history": bool(HISTORY.search(text)),
        "has_english": bool(ENGLISH.search(clean)),
        "changed_clean": clean != raw,
        "changed_spelling": spelled != no_code,
        "changed_abbrev": norm != MULTI_SPACE.sub(" ", spelled).strip(),
        "is_empty": text == "",
        "has_spatial_from": bool(SPATIAL_FROM.search(text)),
    }
    if do_tokenize:
        out["tokens"] = tokenize(text)
        out["tokens_underlying"] = tokenize(under)
    return out


def preprocess_series(s: pd.Series, do_tokenize: bool = True) -> pd.DataFrame:
    """ใช้กับทั้ง corpus: คืน DataFrame หนึ่งแถวต่อข้อความ (segments เก็บเป็น list ของ dict)"""
    rows = [preprocess(x, do_tokenize) for x in s.tolist()]
    df = pd.DataFrame(rows, index=s.index)
    if do_tokenize:
        df["n_tokens"] = df["tokens"].str.len()
    return df
