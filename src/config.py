"""ค่ากลางของโปรเจกต์: path, seed, ขนาด gold standard"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # โฟลเดอร์ repo (โค้ด)

# ข้อมูล โมเดล และผลลัพธ์เก็บบน Google Drive (ไม่อยู่ใน repo)
COLAB_DRIVE_ROOT = "/content/drive/MyDrive/2026/PROJECTS/UNIVERSITY/YEAR 3 Term 2/gr_death"
LOCAL_DRIVE_ROOT = r"G:\My Drive\2026\PROJECTS\UNIVERSITY\YEAR 3 Term 2\gr_death"
DRIVE_SUBPATH = "My Drive/2026/PROJECTS/UNIVERSITY/YEAR 3 Term 2/gr_death"   # Google Drive for desktop บน macOS


def _find_drive_root() -> Path:
    """ลำดับ: env THAI_COD_DRIVE_ROOT > Colab > Google Drive บน Windows > Google Drive บน macOS > โฟลเดอร์ repo"""
    mac = sorted(Path.home().glob(f"Library/CloudStorage/GoogleDrive-*/{DRIVE_SUBPATH}"))
    for cand in (os.environ.get("THAI_COD_DRIVE_ROOT"), COLAB_DRIVE_ROOT, LOCAL_DRIVE_ROOT, *map(str, mac)):
        if cand and Path(cand).exists():
            return Path(cand)
    return ROOT


DRIVE_ROOT = _find_drive_root()

DATA = DRIVE_ROOT / "data"
RAW = DATA / "raw"
DICT_DIR = DATA / "dictionary"
INTERIM = DATA / "interim"
GOLD = DATA / "gold"
LEXICON = ROOT / "lexicon"  # พจนานุกรมคำผิด/ตัวย่อ อยู่ใน repo (commit ได้)
MODELS = DRIVE_ROOT / "models"
REPORTS = DRIVE_ROOT / "reports"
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
