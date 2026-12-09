"""ค่ากลางของโปรเจกต์: path, seed, ขนาด gold standard"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
RAW = DATA / "raw"
DICT_DIR = DATA / "dictionary"
INTERIM = DATA / "interim"
GOLD = DATA / "gold"
LEXICON = DATA / "lexicon"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# ไฟล์ดิบ
RAW_CORPUS = RAW / "gr_death_cut.xlsx"
RAW_THCC = RAW / "db10-tm2012 update 13112013.xlsx"
RAW_43F = RAW / "diagnosis.csv"

# ไฟล์ที่สร้างขึ้น
CORPUS = INTERIM / "corpus.parquet"
DICT_THCC = DICT_DIR / "icd10tm_2012_clean.csv"
DICT_FULL = DICT_DIR / "icd10tm_th_en.csv"
DICT_4CHAR = DICT_DIR / "icd10tm_th_en_4char.csv"

SEED = 42

# gold standard (README หัวข้อ 6)
GOLD_SIZES = {"train": 500, "dev": 300, "test": 700}
GOLD_DOUBLE = 200  # จำนวนข้อความที่ติด label ซ้ำ 2 คน เพื่อวัด Cohen's kappa
ANNOTATION_FIELDS = [
    "ucod_code", "ucod_span", "injury_code", "ill_defined",
    "uncodable", "confidence", "note",
]


def ensure_dirs():
    for d in (DICT_DIR, INTERIM, GOLD, LEXICON, MODELS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
