# CODA v2: สคริปต์ดันความแม่นยำ (3 หลัก / 4 หลัก)

สคริปต์ชุดนี้สร้างโมเดลใน `gr_death/models/coda_v2/` ที่เว็บ (`web/`) ใช้

- ไฟล์กลางทางเก็บที่ `web/data/acc_v2/` (อยู่ใน .gitignore) เปลี่ยนได้ด้วย env `CODA_ACC_WORK`
- อ่านข้อมูลจาก Drive ผ่าน `src/config.py` ตัวเดียวกับ notebook
- ต้องติดตั้งเพิ่มก่อนรัน: `.venv/bin/pip install lightgbm` (ตอนเปิดเว็บไม่ต้องใช้)

## ลำดับการรัน (จากโฟลเดอร์ repo)

```bash
PY=.venv/bin/python; S=scripts/accuracy_v2
$PY $S/extract.py          # ผลของโมเดลเดิม (D1, LR, ...) บน gold 1,500 ข้อความ
$PY $S/analyze.py          # วิเคราะห์ข้อผิดพลาด / เพดานความแม่นยำ (ไม่บังคับ)
$PY $S/train_w.py          # โมเดล W: weak 220k + ชื่อโรคในพจนานุกรม (นาน)
$PY $S/base_feats.py       # ผลของ W + kNN บนคลัง weak
$PY $S/feats_dict.py       # ความคล้ายกับชื่อโรคทุกรหัส 3 หลัก
for f in 0 1 2 3 4 all; do $PY $S/train_w_gold.py $f; done   # W+gold แบบ cross-fit (นานที่สุด)
$PY $S/ranker.py           # CV ของ ranker 3 หลัก บน train+dev
$PY $S/fourth.py           # CV ของ ranker ตัวที่ 4
$PY $S/final.py            # วัดผลบน test ครั้งเดียว -> test_predictions_v2.csv
$PY $S/export_rankers.py   # ส่งออก ranker เป็น JSON สำหรับเว็บ
```

ไฟล์ที่ต้องคัดลอกไป `gr_death/models/coda_v2/` หลังรันเสร็จ:
`w_gold_weights.npz` (จาก train_w_gold all), `w_vec.joblib`, `coda_v2_rankers.json`, `coda_v2_gold_ref.csv`

## ผล (ชุดทดสอบ 698 ข้อความ วัดกับ label ร่าง ยังไม่ผ่านการตรวจของแพทย์)

| | D1 เดิม | CODA v2 |
|---|---|---|
| 3 หลัก อันดับ 1 | 61.2% | 67.5% [64.0, 70.9] |
| 3 หลัก ใน 5 อันดับ | 79.1% | 87.0% |
| 4 หลัก ตรงทั้งรหัส | 45.1% | 60.5% [56.9, 64.0] |
| ตัวที่ 4 ถูก เมื่อ 3 หลักถูก | | 89.6% |

แยกตามความมั่นใจของ label อ้างอิง: ระดับ 3 ได้ 84.4% (3 หลัก) / 75.6% (4 หลัก)
ระดับ 1 ได้ 52.6% / 47.4% ข้อผิดพลาดส่วนใหญ่อยู่ใน label ที่ยังไม่แน่นอน
ตัวเลขจะเปลี่ยนเมื่อได้ label ที่แพทย์ตรวจแล้ว ให้รันใหม่ตั้งแต่ `extract.py`
