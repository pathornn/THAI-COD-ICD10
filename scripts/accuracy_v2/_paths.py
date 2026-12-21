"""path กลางของสคริปต์ความแม่นยำ v2
- REPO  : โฟลเดอร์ repo (หาเองจากตำแหน่งไฟล์นี้)
- DRIVE : โฟลเดอร์ gr_death บน Google Drive (ใช้ src/config.py ตัวเดียวกับ notebook)
- WORK  : ที่เก็บไฟล์กลางทาง (pkl/npz/npy) และผลลัพธ์ ค่าเริ่มต้น web/data/acc_v2 (อยู่ใน .gitignore)
          เปลี่ยนได้ด้วย env CODA_ACC_WORK
สคริปต์ทุกตัว chdir ไปที่ WORK ก่อนทำงาน ไฟล์ที่อ้างแบบชื่อเปล่า ๆ จึงอยู่ที่นั่นทั้งหมด"""
import os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = str(HERE.parents[1])
sys.path.insert(0, REPO + "/src")
sys.path.insert(0, REPO + "/web")      # ranker_v2.Forest (ใช้ใน export_rankers.py)
sys.path.insert(0, str(HERE))          # ให้ import ranker / fourth ได้แม้ chdir แล้ว
import config  # noqa: E402

DRIVE = str(config.DRIVE_ROOT)
WORK = os.environ.get("CODA_ACC_WORK", REPO + "/web/data/acc_v2")
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)
