# Thai Cause-of-Death → ICD-10-TM

**การให้รหัส ICD-10 แก่สาเหตุการตายที่เขียนเป็นข้อความอิสระภาษาไทย ด้วยเทคนิค Natural Language Processing**

โปรเจกต์วิชา NLP ปี 3 เทอม 2 (2026) · pipeline อิงโครงสร้าง Final Project ของเอกสารประกอบการเรียน (บทที่ 1–7)

---

## สารบัญ

1. [ปัญหาและแรงจูงใจ](#1-ปัญหาและแรงจูงใจ)
2. [เป้าหมายและขอบเขต](#2-เป้าหมายและขอบเขต)
3. [คำถามวิจัยและสมมติฐาน](#3-คำถามวิจัยและสมมติฐาน)
4. [ข้อมูล](#4-ข้อมูล)
5. [พจนานุกรม ICD-10](#5-พจนานุกรม-icd-10)
6. [Gold standard: ชุดข้อมูลที่ติด label ด้วยมือ](#6-gold-standard-ชุดข้อมูลที่ติด-label-ด้วยมือ)
7. [นิยาม label และการวัดผล](#7-นิยาม-label-และการวัดผล)
8. [ภาพรวม pipeline](#8-ภาพรวม-pipeline)
9. [รายละเอียดแต่ละโมดูล (M0–M8)](#9-รายละเอียดแต่ละโมดูล-m0m8)
10. [ตารางผลการทดลอง](#10-ตารางผลการทดลอง)
11. [แผนการทำงาน](#11-แผนการทำงาน)
12. [โครงสร้าง repository](#12-โครงสร้าง-repository) (รวม [รายการ notebook](#121-รายการ-notebook-ทั้งหมด))
13. [การติดตั้งและการรัน](#13-การติดตั้งและการรัน)
14. [ข้อควรระวังในการทดลอง](#14-ข้อควรระวังในการทดลอง)
15. [ข้อจำกัด จริยธรรม และลิขสิทธิ์](#15-ข้อจำกัด-จริยธรรม-และลิขสิทธิ์)
16. [สถานะงาน](#16-สถานะงาน)
17. [เอกสารอ้างอิง](#17-เอกสารอ้างอิง)

---

## 1. ปัญหาและแรงจูงใจ

เมื่อมีผู้เสียชีวิต แพทย์หรือเจ้าหน้าที่จะบันทึกสาเหตุการตายเป็น **ข้อความอิสระ (free text) ภาษาไทย** ข้อความนี้ต้องถูกแปลงเป็น **รหัส ICD-10** ตามมาตรฐานสากล เพื่อนำไปทำสถิติการตายระดับประเทศ แต่ข้อความที่เขียนมา **เทียบตรงกับชื่อโรคในบัญชีรหัสไม่ได้** เช่น

| ข้อความที่แพทย์เขียน | ปัญหา | รหัสที่ถูก |
|---|---|---|
| วัณโรคที่สมอง | ไม่มีรหัสชื่อนี้ ต้องรู้ว่าอยู่ใต้ "วัณโรคระบบประสาท" | A17.- |
| อุบัติเหตุ รจย เฉี่ยวชน ตับฉีกขาด | ใช้ตัวย่อ, มีทั้งสาเหตุภายนอกและการบาดเจ็บ | V2x.x (สาเหตุพื้นฐาน) + S36.1 (การบาดเจ็บ) |
| ภาวะหัวใจวายจากไตวาย | มีหลายภาวะ ต้องเลือกสาเหตุพื้นฐาน (ตัวหลัง "จาก") | N19 / N18.- |
| พิษสุราเรื้อร้ง | สะกดผิด | F10.- / K70.- |
| เสียเลือดที่ศรีษะจากการบาดเจ็บ... | สะกดผิด (ศรีษะ → ศีรษะ) | ขึ้นกับสาเหตุภายนอก |

ผลทดลองเบื้องต้นกับข้อมูลจริง 678,794 ข้อความ:

- ข้อความที่ **ตรงกับชื่อโรคภาษาไทยทางการทั้งประโยค มีเพียง 0.14%**
- ข้อความที่ **มีชื่อหมวด 3 หลักทางการปรากฏอยู่ข้างใน มีเพียง 8.4%**

การจับคู่ด้วยข้อความตรงๆ จึงใช้ไม่ได้ ต้องใช้ NLP ช่วย นอกจากนี้ งานวิจัยด้านสถิติชีพของไทยรายงานว่าการตายที่จดทะเบียนราว 35–40% ถูกจัดเป็นสาเหตุที่ไม่ชัดเจน (ill-defined) ระบบที่ช่วยให้รหัสได้สม่ำเสมอ และช่วยชี้ข้อความที่กำกวมให้คนตรวจ จึงมีประโยชน์ต่อคุณภาพข้อมูลการตายของประเทศ

---

## 2. เป้าหมายและขอบเขต

| หัวข้อ | รายละเอียด |
|---|---|
| **โจทย์หลัก** | รับข้อความสาเหตุการตายภาษาไทย แล้ว **จัดเข้า chapter ของ ICD-10** (สาเหตุพื้นฐาน, ~20 คลาสที่ใช้จริง) |
| **โจทย์รอง** | **เสนอรหัสหมวด 3 หลัก 5 อันดับแรก (top-5)** ให้ผู้ให้รหัสเลือก |
| **โจทย์เสริม** | (ก) ตรวจจับข้อความ ill-defined / บอกแค่กลไกการตาย (ข) เลือกสาเหตุพื้นฐานจากข้อความที่มีหลายภาวะ |
| **ตัวชี้วัดหลัก** | Macro-F1 (chapter) และ Top-5 accuracy (3 หลัก) บน gold test set |
| **เกณฑ์ผ่าน** | โมเดลที่ดีที่สุดต้องชนะ baseline แบบจับคู่พจนานุกรม (TF-IDF char n-gram) อย่างมีนัยสำคัญ หรืออธิบายได้ว่าทำไมไม่ชนะ |
| **ผลลัพธ์ที่ส่ง** | GitHub repo, notebook ทีละโมดูล, เว็บแอป Streamlit, รายงาน 8–12 หน้า, สไลด์ 10 นาที |
| **นอกขอบเขต** | การให้รหัสที่ใช้เบิกจ่ายจริง, การตัดสินแทนผู้ให้รหัส (ระบบนี้ **ช่วยแนะนำ** เท่านั้น), ICD-11 |
| **เครื่องมือ** | Python, pandas, PyThaiNLP, rapidfuzz, scikit-learn, gensim, sentence-transformers, Hugging Face transformers, TensorFlow/Keras หรือ PyTorch, Streamlit, Google Colab (GPU) |

---

## 3. คำถามวิจัยและสมมติฐาน

**คำถามหลัก:** เทคนิค NLP สามารถแปลงสาเหตุการตายที่เขียนเป็นข้อความอิสระภาษาไทยให้เป็นรหัส ICD-10 ได้แม่นยำเพียงใด และวิธีใดเหมาะสมที่สุดเมื่อข้อมูลที่มี label มีจำกัด

| # | คำถามย่อย | สมมติฐาน | วิธีวัด |
|---|---|---|---|
| **RQ1** | วิธีจับคู่พจนานุกรม (exact / fuzzy / TF-IDF), ML แบบมีผู้สอน (NB, LR) และโมเดล pretrained (WangchanBERTa, multilingual sentence embedding) ให้ผลต่างกันอย่างไร | โมเดล pretrained ดีที่สุด แต่ TF-IDF char n-gram เป็น baseline ที่แข็งแรงเพราะทนต่อคำสะกดผิด | Macro-F1, Top-1/Top-5, MRR บน test set เดียวกัน + bootstrap CI |
| **RQ2** | การ preprocess เฉพาะข้อความแพทย์ไทย (แก้คำสะกดผิด, ขยายตัวย่อ, แยกข้อความหลายสาเหตุ) ช่วยเพิ่มความแม่นยำได้เท่าใด | การแยกข้อความหลายสาเหตุ (เลือกส่วนหลัง "จาก") ช่วยมากที่สุด | Ablation study: ปิดทีละขั้น แล้ววัด Macro-F1 / Top-5 |
| **RQ3** | ข้อมูลไม่มี label 680k ข้อความช่วยได้หรือไม่ เมื่อมี gold label น้อย (ผ่าน embedding ที่ฝึกเอง และ weak supervision) | ช่วยมากเมื่อ gold น้อย (100–250) และส่วนต่างลดลงเมื่อ gold มากขึ้น | Learning curve ที่ gold 100 / 250 / 500 ข้อความ เทียบมีกับไม่มี weak label / embedding |
| **RQ4** | การจับคู่ข้ามภาษา (ใช้ชื่อโรคภาษาอังกฤษร่วมกับภาษาไทย) ช่วยเพิ่มผลหรือไม่ | ช่วยเฉพาะรหัสที่ไม่มีชื่อไทย และในโมเดล multilingual | Recall@5 ของ retrieval แบบ ไทยอย่างเดียว / อังกฤษอย่างเดียว / ไทย+อังกฤษ |
| **RQ5** | ข้อมูลมีสัดส่วน ill-defined / กลไกการตายเท่าใด และโมเดลตรวจจับกลุ่มนี้ได้แม่นแค่ไหน | ≥ 15% ของข้อความมีเฉพาะกลไกการตาย และตรวจจับได้ F1 ≥ 0.85 | สัดส่วนใน gold + F1 ของ binary classifier |
| **RQ6** | ระบบให้รหัสอัตโนมัติได้กี่ % ของข้อมูล ที่ precision ≥ 95% (ส่วนที่เหลือส่งให้คนตรวจ) | ≥ 40% ที่ระดับ chapter | Coverage–precision curve โดยตั้ง threshold ความมั่นใจ |

---

## 4. ข้อมูล

### 4.1 ชุดข้อมูลหลัก: `gr_death_cut.xlsx`

| รายการ | ค่า |
|---|---|
| จำนวนแถว | 678,794 |
| คอลัมน์ | `DIAG` (คอลัมน์เดียว: ข้อความสาเหตุการตาย) |
| ความซ้ำ | **ไม่มีแถวซ้ำเลย** — เป็นรายการข้อความที่ไม่ซ้ำกัน (distinct strings) ไม่ใช่ข้อมูลรายบุคคล |
| ความยาว | เฉลี่ย 32 ตัวอักษร, มัธยฐาน 32, สูงสุด 60 |
| ข้อความชนเพดาน 60 ตัวอักษร (น่าจะถูกตัดท้าย) | 0.4% |
| การเรียงลำดับ | เรียงตามตัวอักษร (ห้ามตัดเอาส่วนหัวมาใช้เป็นตัวอย่าง ต้องสุ่ม) |

> ⚠️ เนื่องจากทุกแถวไม่ซ้ำกันและไม่มีจำนวนความถี่ ผลการวัดทั้งหมดจึงเป็น **ต่อข้อความที่ไม่ซ้ำ** ไม่ใช่ต่อผู้เสียชีวิต ถ้าเจ้าของข้อมูลมีจำนวนความถี่ของแต่ละข้อความ ควรขอมาเพื่อทำ weighted evaluation

### 4.2 ลักษณะเด่นที่พบ (EDA เบื้องต้นบนข้อมูลเต็ม)

| ลักษณะ | สัดส่วน | ผลต่อการออกแบบ |
|---|---|---|
| มีหลายภาวะในข้อความเดียว (`จาก`, `ร่วมกับ`, `,`, `และ`) | 47.5% | ต้องมีขั้นแยกส่วนและเลือกสาเหตุพื้นฐาน |
| มีคำว่า `จาก` | 27.8% | "A จาก B" → สาเหตุพื้นฐานมักเป็น B |
| บอกกลไกการตาย (`ล้มเหลว`, `หยุดเต้น`, `วาย`) | 15.5% | กลุ่มเสี่ยง ill-defined |
| ติดเชื้อ | 14.9% | มักเป็น sepsis ที่ต้องหาสาเหตุต้นทาง |
| จราจร / รถ | 10.0% | สาเหตุพื้นฐานอยู่ในหมวด V (สาเหตุภายนอก) |
| อุบัติเหตุ | 9.7% | — |
| มะเร็ง | 8.2% | — |
| สะกดผิด `ศรีษะ` | 3.1% | ตัวอย่างคำผิดที่พบบ่อย → ทำพจนานุกรมแก้คำผิด |
| ขึ้นต้นด้วย `สันนิษฐาน` / `น่าจะ` / `คาดว่า` | 2.5% | ตัดออกจากข้อความ แต่เก็บไว้เป็น feature |
| ถูกยิง / แทง / ทำร้าย | 2.0% | หมวด X85–Y09 |
| ชรา | 2.0% | R54 (ill-defined) |
| ไม่ทราบ / ไม่ระบุ / ดูบันทึก | 1.3% | ให้รหัสไม่ได้ → R99 หรือ uncodable |
| ฆ่าตัวตาย / ผูกคอ | 0.9% | หมวด X60–X84 |
| มีภาษาอังกฤษปน | 0.3% | lowercase + ขยายตัวย่อ (CA, MI, DM...) |

---

## 5. พจนานุกรม ICD-10

| ไฟล์ | แหล่งที่มา | จำนวน | ภาษา | บทบาทในโปรเจกต์ |
|---|---|---|---|---|
| `db10-tm2012 update 13112013.xlsx` | THCC (ศูนย์มาตรฐานรหัสและข้อมูลสุขภาพแห่งชาติ) "ฐานข้อมูลรหัส ICD-10-TM 2012" | 37,024 รหัส | อังกฤษเท่านั้น | ใช้อ้างอิงว่ารหัสถูกต้อง (เป็นแหล่งทางการ) |
| `icd10tm_2012_clean.csv` | สร้างจากไฟล์ด้านบนด้วย `prep_icd10tm.py` | 37,024 | อังกฤษ | + chapter, code3, code4, ธง ill-defined |
| `diagnosis.csv` | มาตรฐาน 43 แฟ้ม ผ่าน GitHub `dev-ict-moph/standard-code` | 43,790 | ไทย + อังกฤษ | แหล่งชื่อโรคภาษาไทย |
| **`icd10tm_th_en.csv`** | รวมสองแหล่งด้วย `build_icd_dict.py` | 43,777 (มีชื่อไทย 41,254) | ไทย + อังกฤษ | พจนานุกรมเต็ม |
| **`icd10tm_th_en_4char.csv`** | ตัดเหลือระดับ 3–4 หลัก | 14,742 (มีชื่อไทย 14,519) | ไทย + อังกฤษ | **พจนานุกรมหลัก** สำหรับ retrieval และ label space |

คอลัมน์หลักของ `icd10tm_th_en.csv`

| คอลัมน์ | ความหมาย |
|---|---|
| `code`, `code_dot` | รหัสแบบไม่มีจุด (`A170`) และมีจุด (`A17.0`) |
| `code3`, `code4` | รหัสระดับ 3 และ 4 หลัก |
| `chapter` | เลข chapter แบบโรมัน (I–XXII) |
| `name_th`, `name_en` | ชื่อโรคภาษาไทย / อังกฤษ |
| `code3_th`, `code3_en` | ชื่อหมวด 3 หลัก เช่น A17 = "วัณโรคระบบประสาท" |
| `is_heading` | รหัส 3 หลักที่มีรหัสย่อย (เป็นหัวข้อ ลงบันทึกจริงไม่ได้) |
| `ill_defined` | อยู่ใน chapter XVIII (R00–R99) |
| `th_missing` | ยังไม่มีชื่อไทย (ส่วนใหญ่อยู่ในหมวด Y, F, N, M) |
| `in_thcc2012` | มีอยู่ในฐานข้อมูล THCC 2012 |

**ข้อสังเกตของพจนานุกรม**
- หมวด V–Y ใน ICD-10-TM มีหลักที่ 5 ระบุกิจกรรม (เช่น "ขณะเล่นกีฬา") ทำให้มีถึง 23,241 รหัส การให้รหัสสาเหตุการตายใช้แค่ระดับ 4 หลัก จึงใช้ไฟล์ `_4char`
- คำอธิบายภาษาอังกฤษมีคำสะกดผิดบางคำ (เช่น "Cardica arrest") ไม่แก้ในไฟล์ต้นฉบับ แต่ normalize ตอน preprocess
- รหัสที่มีดอกจัน เช่น `(G01*)` คือรหัส manifestation สาเหตุการตายต้องใช้รหัส etiology (†) เสมอ

**แหล่งเสริม (ไม่บังคับ)**
- THCC ICD-10-TM Online (HTML, ปี 2007): มี inclusion terms ใต้แต่ละรหัส ใช้เป็นคำพ้องเพิ่มได้ ต้อง scrape เอง
- WHO ICD-10 ClaML: โครงสร้างลำดับชั้นทางการ ใช้ตรวจ chapter/block
- Hugging Face `Tippawan/medical_translation_v.2`: คู่ศัพท์แพทย์อังกฤษ–ไทยแบบภาษาพูด (ต้องตรวจขนาดและคุณภาพก่อนใช้)

---

## 6. Gold standard: ชุดข้อมูลที่ติด label ด้วยมือ

ชุดข้อมูลหลักไม่มีรหัส ICD เลย จึงต้องสร้าง gold standard เอง

### 6.1 การสุ่มตัวอย่าง

- สุ่ม **1,500 ข้อความ** จากข้อมูลเต็ม (simple random sampling, `seed=42`)
- เพิ่ม oversample ข้อความที่มีหลายภาวะ / อุบัติเหตุ ได้ไม่เกิน 20% ถ้าคลาสใดน้อยเกินไป (ระบุในรายงาน)
- แบ่งครั้งเดียว และบันทึกไฟล์ทันที

| ชุด | จำนวน | ใช้ทำอะไร |
|---|---|---|
| `gold_train` | 500 | ฝึกโมเดลแบบมีผู้สอน, learning curve (100/250/500) |
| `gold_dev` | 300 | เลือก hyperparameter, threshold, error analysis |
| `gold_test` | 700 | **วัดผลครั้งเดียวตอนท้าย** ห้ามเปิดดูระหว่างพัฒนา |

### 6.2 ฟิลด์ที่ต้องติด

| ฟิลด์ | ค่า | หมายเหตุ |
|---|---|---|
| `text` | ข้อความต้นฉบับ | — |
| `ucod_code` | รหัสสาเหตุพื้นฐาน ระดับ 4 หลัก (หรือ 3 หลักถ้าไม่มีหลักย่อย) | ต้องอยู่ใน `icd10tm_th_en_4char.csv` |
| `ucod_span` | ส่วนของข้อความที่เป็นสาเหตุพื้นฐาน | ใช้ตอบ RQ2 / โจทย์เสริม (ข) |
| `injury_code` | รหัสการบาดเจ็บ S/T (เฉพาะการตายจากการบาดเจ็บ) | ไม่บังคับ |
| `ill_defined` | true / false | ข้อความบอกแค่กลไกการตาย หรือ R-code |
| `uncodable` | true / false | ข้อความไม่พอจะให้รหัส หรือถูกตัดท้ายจนเสียความหมาย |
| `confidence` | 1–3 | ความมั่นใจของผู้ติด label |
| `note` | ข้อความอิสระ | — |

### 6.3 แนวทางการให้รหัส (annotation guideline ฉบับย่อ)

อ้างอิง ICD-10-TM Volume 5 (Standard Coding Guidelines) และหลักการเลือกสาเหตุการตายพื้นฐานของ WHO แบบย่อ:

1. **"A จาก B"** → สาเหตุพื้นฐานคือ B (ถ้า B เป็นสาเหตุของ A ได้จริง)
2. **กลไกการตาย** (หัวใจหยุดเต้น, หัวใจล้มเหลว, ระบบหายใจล้มเหลว) ไม่ใช้เป็นสาเหตุพื้นฐาน ถ้ามีภาวะอื่นที่ระบุในข้อความ
3. **ชราภาพ (R54)** ใช้เมื่อไม่มีภาวะอื่นระบุเท่านั้น
4. **การตายจากการบาดเจ็บ** → สาเหตุพื้นฐานคือ **สาเหตุภายนอก (V01–Y89)** ไม่ใช่การบาดเจ็บ (S/T) ส่วนการบาดเจ็บใส่ใน `injury_code`
5. **dagger/asterisk** → ใช้รหัส etiology (†) เช่น A17.0 ไม่ใช่ G01*
6. ข้อความที่มีหลายภาวะที่ไม่สัมพันธ์กัน → เลือกภาวะที่ร้ายแรงที่สุด แล้วบันทึกใน `note`
7. คำนำหน้า "สันนิษฐาน" / "น่าจะ" → ให้รหัสตามภาวะที่สันนิษฐาน

### 6.4 ความน่าเชื่อถือของ label

- ผู้ติด label 2 คน ติดซ้ำกัน **200 ข้อความ** แล้วรายงาน **Cohen's κ** ระดับ chapter และ 3 หลัก (เป้าหมาย κ ≥ 0.75 ที่ระดับ chapter)
- ข้อความที่ไม่ตรงกัน → ประชุมตัดสิน หรือให้อาจารย์ / ผู้ให้รหัส (coder) ตัดสิน
- ถ้าเป็นไปได้ ให้ผู้ให้รหัสมืออาชีพตรวจ 100 ข้อความแบบสุ่ม แล้วรายงาน accuracy ของ gold

---

## 7. นิยาม label และการวัดผล

### 7.1 ระดับของ label

| ระดับ | จำนวนคลาส (โดยประมาณ) | ใช้กับ |
|---|---|---|
| Chapter | ~20 ที่ปรากฏจริง | โจทย์หลัก (classification) |
| หมวด 3 หลัก | ~2,000 (long tail) | โจทย์รอง (retrieval / ranking) |
| ระดับ 4 หลัก | ~14,700 | วัดผลเสริม |
| Ill-defined | 2 | โจทย์เสริม (ก) |

### 7.2 ตัวชี้วัด

| ตัวชี้วัด | ระดับ | เหตุผล |
|---|---|---|
| **Macro-F1** | Chapter | คลาสไม่สมดุล (ใช้แทน accuracy) |
| Micro-F1 / Accuracy | Chapter | รายงานประกอบ |
| **Top-1 / Top-5 accuracy** | 3 หลัก | ระบบเสนอ 5 ตัวเลือกให้ผู้ให้รหัส |
| MRR (Mean Reciprocal Rank) | 3 หลัก | วัดลำดับของคำตอบที่ถูก |
| Recall@k | Retrieval | วัดว่าคำตอบที่ถูกอยู่ใน k ตัวเลือกแรกหรือไม่ |
| F1 | Ill-defined | binary classification |
| Coverage @ precision ≥ 95% | Chapter | ตอบ RQ6: สัดส่วนที่ให้รหัสอัตโนมัติได้อย่างปลอดภัย |
| Cohen's κ | Gold | ความน่าเชื่อถือของ label |

ทุกตัวเลขบน test set รายงานพร้อม **95% bootstrap confidence interval** (1,000 รอบ) และทดสอบความต่างระหว่างโมเดลด้วย **paired bootstrap** หรือ **McNemar's test**

---

## 8. ภาพรวม pipeline

```
                        ┌─────────────────────────────┐
 gr_death_cut.xlsx ───▶ │ M0 Data & Dictionary prep    │ ◀─── THCC 2012 + 43 แฟ้ม
   (678,794 ข้อความ)    └──────────────┬──────────────┘
                                       ▼
                        ┌─────────────────────────────┐
                        │ M1 Preprocessing (ไทยแพทย์)  │  clean · normalize · แก้คำผิด
                        │    src/preprocess.py         │  ขยายตัวย่อ · แยกหลายสาเหตุ · ตัดคำ
                        └──────────────┬──────────────┘
                                       ▼
                        ┌─────────────────────────────┐
                        │ M2 EDA                       │ ──▶ อัปเดตพจนานุกรมคำผิด/ตัวย่อใน M1
                        └──────────────┬──────────────┘
           ┌───────────────────────────┼────────────────────────────┐
           ▼                           ▼                            ▼
 ┌───────────────────┐     ┌────────────────────────┐    ┌──────────────────────┐
 │ M3 Language Model │     │ M4 Representation &    │    │ Gold standard (§6)    │
 │ แก้คำผิด · เติมคำ  │     │ Retrieval (zero-shot)  │    │ train / dev / test    │
 │ LM classifier     │     │ TF-IDF · W2V · SBERT   │    └──────────┬───────────┘
 └─────────┬─────────┘     └───────────┬────────────┘               │
           │                           ▼                            │
           │               ┌────────────────────────┐               │
           │               │ M5 Weak labels + ML    │ ◀─────────────┤
           └──────────────▶│ NB · LR · SVM          │               │
                           └───────────┬────────────┘               │
                                       ▼                            │
                           ┌────────────────────────┐               │
                           │ M6 Deep Learning       │ ◀─────────────┤
                           └───────────┬────────────┘               │
                                       ▼                            │
                           ┌────────────────────────┐               │
                           │ M7 Sequence &          │ ◀─────────────┘
                           │ Transformers           │
                           │ BiLSTM · WangchanBERTa │
                           │ Retrieve-then-rerank   │
                           └───────────┬────────────┘
                                       ▼
                        ┌─────────────────────────────┐
                        │ M8 Ill-defined · UCOD ·      │
                        │    Streamlit App             │
                        └─────────────────────────────┘
```

หลักการสำคัญ (เหมือน Final Project ในเอกสารเรียน)
- **ทุกโมดูลใช้ฟังก์ชัน preprocess ชุดเดียวกัน** (`src/preprocess.py`) เพื่อป้องกัน training–serving skew
- **ทุกโมเดลวัดผลบน gold test set ชุดเดียวกัน** และเปิด test set ครั้งเดียวตอนท้าย

### แผนที่โมดูลกับบทเรียน

| โมดูล | สิ่งที่สร้าง | บทที่ใช้ |
|---|---|---|
| M0 Data & Dictionary | พจนานุกรมไทย–อังกฤษ, gold standard | — |
| M1 Preprocessing | clean / normalize / แก้คำผิด / แยกหลายสาเหตุ / tokenize | บทที่ 1 |
| M2 EDA | ลักษณะข้อมูล, คำผิด, ตัวย่อ, n-gram | บทที่ 2 (+1) |
| M3 Language Model | char n-gram แก้คำผิด, word n-gram เติมคำ, LM classifier | บทที่ 3 (+5) |
| M4 Representation & Retrieval | TF-IDF char/word, Word2Vec/FastText, sentence embedding, ค้นหารหัส | บทที่ 4 |
| M5 Machine Learning | weak supervision, NB, LR, SVM, error analysis | บทที่ 5 (+2, 4) |
| M6 Deep Learning | Dense บน TF-IDF, Embedding + pooling, FastText init | บทที่ 6 (+4) |
| M7 Sequence & Transformers | BiLSTM/GRU, attention, WangchanBERTa, reranker | บทที่ 7 |
| M8 Ill-defined, UCOD, App | ตรวจจับข้อความกำกวม, เลือกสาเหตุพื้นฐาน, เว็บแอป | บทที่ 1, 3, 4, 5, 7 |

---

## 9. รายละเอียดแต่ละโมดูล (M0–M8)

### M0: Data & Dictionary Preparation

**เป้าหมาย:** เตรียมข้อมูลดิบ พจนานุกรม และ gold standard ให้พร้อมสำหรับทุกโมดูล

ขั้นตอน
1. อ่าน `gr_death_cut.xlsx` → บันทึกเป็น `data/interim/corpus.parquet` พร้อมคอลัมน์ `id` (เลขแถวต้นฉบับ)
2. รัน `prep_icd10tm.py` → `icd10tm_2012_clean.csv`
3. รัน `build_icd_dict.py` → `icd10tm_th_en.csv`, `icd10tm_th_en_4char.csv`
4. สุ่ม gold 1,500 ข้อความ → `data/gold/to_annotate.csv` แล้วแบ่ง train/dev/test (§6)
5. ติด label ตาม guideline (§6.3) และวัด κ (§6.4)
6. ตัดข้อความใน gold ทั้งหมดออกจาก corpus ที่ใช้ทำ weak label / ฝึก embedding (ป้องกัน leakage)

**Notebook:** `notebooks/00_data_dictionary.ipynb`

สิ่งที่ต้องส่ง: `data/gold/{train,dev,test}.csv`, `docs/annotation_guideline.md`, รายงาน κ

---

### M1: Preprocessing Pipeline (บทที่ 1)

**เป้าหมาย:** เขียน `src/preprocess.py` ที่ทุกโมดูลเรียกใช้ร่วมกัน

| ขั้น | สิ่งที่ทำ | ตัวอย่าง | เหตุผล |
|---|---|---|---|
| Cleaning | ลบเครื่องหมายคำพูด, `-` ที่หัว/ท้าย, ช่องว่างซ้ำ | `" จมน้ำ "` → `จมน้ำ`, `- ตับแตก -` → `ตับแตก` | ไม่ใช่เนื้อหา |
| Normalization | `pythainlp.util.normalize` แก้ลำดับสระ/วรรณยุกต์, ย่ออักษรซ้ำ | — | คำเดียวกันต้องเป็นโทเคนเดียวกัน |
| แก้คำสะกดผิด | พจนานุกรมคำผิด (สร้างจาก M2 + M3) | `ศรีษะ` → `ศีรษะ`, `อัสเสบ` → `อักเสบ`, `กระโหลก` → `กะโหลก`, `เรื้อร้ง` → `เรื้อรัง` | ข้อมูลมีคำผิดเยอะ |
| ขยายตัวย่อ | พจนานุกรมตัวย่อ | `รจย`/`จยย` → `รถจักรยานยนต์`, `CA` → `มะเร็ง`, `DM` → `เบาหวาน`, `HT` → `ความดันโลหิตสูง`, `CKD` → `ไตวายเรื้อรัง` | ตัวย่อไม่อยู่ในพจนานุกรม ICD |
| Lowercasing | ใช้กับภาษาอังกฤษที่ปน | `Sepsis` → `sepsis` | — |
| Hedge removal | ตัด `สันนิษฐาน(ว่า)`, `น่าจะ`, `คาดว่า` ออก แต่เก็บธง `is_hedged` | — | ไม่เปลี่ยนรหัส แต่เป็น feature |
| **แยกหลายสาเหตุ** | แยกด้วย `จาก`, `เนื่องจาก`, `ร่วมกับ`, `,`, `และ`, `ทำให้` → list ของ segment พร้อมบทบาท (`immediate` / `underlying` / `other`) | `ภาวะหัวใจวายจากไตวาย` → [`ภาวะหัวใจวาย` (immediate), `ไตวาย` (underlying)] | 47.5% ของข้อมูลมีหลายภาวะ |
| Tokenization | `word_tokenize(engine="newmm")` + **custom dictionary** จากคำใน `name_th` เทียบกับ engine อื่นอย่างน้อย 1 ตัว | `เยื่อหุ้มสมองอักเสบ` ไม่ควรถูกตัดผิด | ศัพท์แพทย์มักถูกตัดผิด |
| Stop words | ใช้ `thai_stopwords()` แต่ **เก็บ** `จาก`, `ไม่`, `ร่วม`, `เนื่อง`, `ทำให้` | — | คำเหล่านี้บอกโครงสร้างสาเหตุ |
| Stemming / Lemmatization | ไม่ใช้กับภาษาไทย | — | ภาษาไทยไม่ผันคำ |

ฟังก์ชันที่ต้องมี
```python
clean_text(t: str) -> str
normalize_medical(t: str) -> str             # แก้คำผิด + ขยายตัวย่อ
split_causes(t: str) -> list[dict]           # [{"text": ..., "role": "underlying"}, ...]
tokenize(t: str, remove_stop=False) -> list[str]
preprocess(t: str) -> dict                   # รวมทุกขั้น คืน clean, segments, tokens, flags
```

เคล็ดลับเรื่องเวลา: ตัดคำ 680k ข้อความครั้งเดียว แล้วบันทึกคอลัมน์ `tokens` ลง parquet

**Notebook:** `notebooks/01_preprocessing.ipynb`

สิ่งที่ต้องส่ง: `src/preprocess.py`, `data/lexicon/{spelling,abbrev}.csv`, `tests/test_preprocess.py` อย่างน้อย 8 กรณี (เครื่องหมายคำพูด, คำผิด, ตัวย่อ, hedge, แยก `จาก`, แยก `,`, ภาษาอังกฤษปน, ศัพท์แพทย์ยาวต้องไม่ถูกตัดผิด), ตารางเทียบ tokenizer 2 engine กับ 20 ข้อความ

---

### M2: Exploratory Data Analysis (บทที่ 2)

**เป้าหมาย:** ตอบคำถามเกี่ยวกับข้อมูลด้วยตัวเลขและกราฟก่อนสร้างโมเดล ทุกการตัดสินใจใน M3–M8 ต้องอ้างอิงผลจาก EDA ได้

| ขั้น EDA | คำถามที่ต้องตอบ | ผลที่นำไปใช้ต่อ |
|---|---|---|
| 1. ข้อมูลพื้นฐาน | ความยาว, ข้อความชนเพดาน 60 ตัว, ข้อความว่าง/สั้นผิดปกติ | กฎกรองข้อมูล, ธง `uncodable` |
| 2. ปัญหาและความผิดปกติ | คำผิดที่พบบ่อย, ตัวย่อ, ภาษาอังกฤษปน, เครื่องหมายแปลกๆ | พจนานุกรมคำผิด/ตัวย่อใน M1 |
| 3. ลักษณะข้อความ | คำ/bigram/trigram ที่พบบ่อย, word cloud, concordance ของ `จาก`, `ร่วมกับ`, `สันนิษฐาน` | กฎแยกหลายสาเหตุ |
| 4. เทียบกับพจนานุกรม | กี่ % ตรงชื่อทางการ, กี่ % มีชื่อหมวดอยู่ข้างใน, คำไหนพบบ่อยแต่ไม่อยู่ในพจนานุกรม | ขอบเขตของ baseline, รายการคำพ้องที่ต้องเพิ่ม |
| 5. กลุ่มสาเหตุ | สัดส่วนโดยประมาณของอุบัติเหตุ / มะเร็ง / ติดเชื้อ / กลไกการตาย | คาดการณ์ class imbalance |
| 6. Gold (หลังติด label) | การกระจาย chapter, จำนวนรหัส 3 หลักที่ไม่ซ้ำ, สัดส่วน ill-defined | class_weight, label space |

**Notebook:** `notebooks/02_eda.ipynb`

สิ่งที่ต้องส่ง: กราฟอย่างน้อย 6 รูป และสรุป 5–8 ข้อว่าเจออะไร แต่ละข้อนำไปใช้ทำอะไรต่อ

---

### M3: Language Model (บทที่ 3)

**เป้าหมาย:** ใช้ n-gram LM กับโจทย์นี้ 3 อย่าง

**3.1 Character n-gram สำหรับแก้คำผิด**
- ฝึก char n-gram (n = 3–5) บน `name_th` ของพจนานุกรม + ข้อความที่สะกดถูกใน corpus
- ใช้ perplexity ระดับคำหาคำที่ "แปลก" → เสนอคำแก้ด้วย edit distance (rapidfuzz) แล้วจัดอันดับด้วย LM
- ผลที่ได้ป้อนกลับไปเป็นพจนานุกรมคำผิดใน M1

**3.2 Word n-gram สำหรับเติมคำ**
- ฝึก bigram/trigram บนคอลัมน์ `tokens` (ไม่ตัด stopwords), เทียบ Laplace กับ Kneser-Ney ด้วย perplexity บน dev
- ใช้เติมคำในแอป: แพทย์พิมพ์ "เลือดออกใน" → เสนอ "สมอง", "ช่องท้อง", ...

**3.3 LM classifier แบบ generative** (รันใน `05_weak_supervision_ml.ipynb` เพราะต้องใช้ weak label)
- ฝึก LM แยกตาม chapter (ใช้ weak label จาก M5) แล้วจัดข้อความเข้า chapter ที่ให้ log P สูงสุด รวมกับ prior
- unigram = Multinomial NB → เทียบ bigram เพื่อดูว่าลำดับคำช่วยไหม

**Notebook:** `notebooks/03_language_model.ipynb`

สิ่งที่ต้องส่ง: ตาราง perplexity (n × smoothing), ตัวอย่างการแก้คำผิด 10 ตัวอย่าง, ตัวอย่างการเติมคำ 5 ตัวอย่าง, Macro-F1 ของ LM classifier

---

### M4: Representation & Retrieval (บทที่ 4)

**เป้าหมาย:** สร้างระบบค้นหารหัส ICD จากข้อความ **โดยไม่ต้องมี label** (zero-shot) ใช้เป็น baseline และเป็นแหล่ง weak label

**4.1 Baseline แบบจับคู่พจนานุกรม**

| รหัส | วิธี | เอกสารฝั่งพจนานุกรม |
|---|---|---|
| B0 | Exact match หลัง normalize | `name_th`, `code3_th` |
| B1 | Fuzzy match (rapidfuzz `token_set_ratio`) | `name_th`, `code3_th` |
| B2 | **TF-IDF char n-gram (2–4) + cosine** | `name_th` + `code3_th` รวมเป็นเอกสารต่อรหัส |
| B3 | B2 + preprocess เต็ม (แก้คำผิด, ตัวย่อ, เลือก segment `underlying`) | เหมือน B2 |
| B4 | B3 + คำพ้องที่สร้างจาก EDA/Word2Vec | เหมือน B2 + คำพ้อง |

**4.2 Word embedding จาก corpus 680k**
- ฝึก Word2Vec (Skip-gram vs CBOW) และ **FastText** (รับมือคำผิดได้ดีกว่าเพราะใช้ subword) บนข้อมูลที่ตัด gold ออกแล้ว
- ใช้หาคำพ้อง/คำผิด: `most_similar("ศีรษะ")` ควรเจอ `ศรีษะ`, `หัว`
- วาด PCA/t-SNE ของ 100 คำที่พบบ่อย ชี้กลุ่มคำ (อวัยวะ, อุบัติเหตุ, การติดเชื้อ)

**4.3 Sentence embedding และการจับคู่ข้ามภาษา (RQ4)**
- โมเดล multilingual เช่น `paraphrase-multilingual-MiniLM-L12-v2`, `intfloat/multilingual-e5-base`, `BAAI/bge-m3` (ตรวจ model card ว่ารองรับภาษาไทย)
- เทียบเอกสารฝั่งพจนานุกรม 3 แบบ: ไทยอย่างเดียว / อังกฤษอย่างเดียว / ไทย + อังกฤษ

**การวัดผล:** Recall@1/5/10 และ MRR บน `gold_dev` (ระดับ 3 หลัก)

**Notebook:** `notebooks/04_representation_retrieval.ipynb`

สิ่งที่ต้องส่ง: ตาราง Recall@k ของ B0–B4 และ sentence model, ผล `most_similar` ของคำสำคัญ 5 คำ, รูป PCA/t-SNE, ตัวอย่างที่จับคู่ถูก/ผิด

---

### M5: Weak Supervision & Machine Learning Baselines (บทที่ 5)

**เป้าหมาย:** สร้าง training set ขนาดใหญ่จาก weak label แล้วฝึก baseline ที่แข็งแรง

**5.1 Weak labeling**
- กฎ keyword ที่แม่นสูง (เช่น `จมน้ำ` → W74, `ผูกคอ` → X70, `อุบัติเหตุจราจร` + `รถจักรยานยนต์` → V2x, `มะเร็งตับ` → C22)
- ผลจาก B3/B4 ที่ cosine สูงกว่า threshold (เลือก threshold บน `gold_dev` ให้ precision ≥ 90%)
- รวมด้วย majority vote หรือ label model แบบง่าย แล้ววัด precision/coverage ของ weak label บน `gold_dev`

**5.2 การทดลอง**

| รหัส | Feature | โมเดล | ข้อมูลฝึก |
|---|---|---|---|
| E1 | BoW word | Multinomial NB | weak |
| E2 | TF-IDF char (2–4) + word (1–2) | Complement NB | weak |
| E3 | TF-IDF char + word | Logistic Regression (`class_weight="balanced"`) | weak |
| E4 | เหมือน E3 | Logistic Regression | weak + `gold_train` |
| E5 | เหมือน E3 | Linear SVM (calibrated) | weak + `gold_train` |
| E6 | FastText เฉลี่ย | Logistic Regression | weak + `gold_train` |
| E7 | n-gram LM ต่อ chapter (M3) | Generative | weak |

- Learning curve (RQ3): E4 ที่ `gold_train` = 0 / 100 / 250 / 500 ทั้งแบบมีและไม่มี weak label
- ปรับ hyperparameter ด้วย cross-validation บนข้อมูลฝึก หรือ `gold_dev` เท่านั้น

**5.3 Error analysis**
- Confusion matrix ระดับ chapter (คาดว่าสับสนระหว่าง IX กับ XVIII และ I กับ X จาก sepsis/ปอดอักเสบ)
- ดูน้ำหนัก LR 20 คำแรกต่อ chapter ว่าสมเหตุสมผลไหม
- สุ่มข้อความที่ทายผิด 50 ข้อความจาก `gold_dev` จัดหมวดสาเหตุ: คำผิด, ตัวย่อ, หลายภาวะเลือกผิด, กลไกการตาย, ข้อความถูกตัด, label ผิด

**Notebook:** `notebooks/05_weak_supervision_ml.ipynb`

สิ่งที่ต้องส่ง: precision/coverage ของ weak label, ผล E1–E7 ในตารางผล, learning curve, confusion matrix, ตาราง error 50 ข้อความ, `models/lr_tfidf.joblib`

---

### M6: Deep Learning (บทที่ 6)

| รหัส | โมเดล |
|---|---|
| D1 | Dense (ReLU + Dropout) บน TF-IDF vector จาก M4 |
| D2 | Embedding (ฝึกจากศูนย์) + GlobalAveragePooling1D |
| D3 | Embedding + GlobalMaxPooling1D |
| D4 | D3 แต่ init Embedding ด้วย FastText จาก M4 (`trainable=False` vs `True`) |

- output `Dense(n_chapters, softmax)`, loss `sparse_categorical_crossentropy`
- `class_weight` + `EarlyStopping(monitor="val_loss", restore_best_weights=True)`
- `maxlen` = เปอร์เซ็นไทล์ที่ 95 ของจำนวนโทเคน (จาก M2)
- วาด learning curve ทุกโมเดล ชี้ epoch ที่เริ่ม overfit

**Notebook:** `notebooks/06_deep_learning.ipynb`

สิ่งที่ต้องส่ง: ผล D1–D4, learning curve 4 รูป, คำอธิบายว่า FastText init ช่วยไหม และช่วยมากขึ้นเมื่อข้อมูลฝึกน้อยลงหรือไม่

---

### M7: Sequence Models & Transformers (บทที่ 7)

**7.1 RNN family**
- S1 `Bidirectional(LSTM(64))` · S2 `Bidirectional(GRU(64))` · S3 S1 + FastText init
- S4 BiLSTM + attention pooling → ใช้แสดงคำที่โมเดลให้น้ำหนักในแอป

**7.2 WangchanBERTa**
- Fine-tune `airesearch/wangchanberta-base-att-spm-uncased` ด้วย `AutoModelForSequenceClassification` บน Colab GPU
- ส่ง **ข้อความดิบที่ผ่าน clean/normalize แล้ว** (ไม่ใช่ tokens) เพราะโมเดลมี SentencePiece tokenizer ของตัวเอง
- `max_length=64` (ข้อความยาวไม่เกิน 60 ตัวอักษร)
- ฝึก 2 หัว: chapter (โจทย์หลัก) และ 3 หลัก (เฉพาะหมวดที่มีตัวอย่าง ≥ 20)

**7.3 Retrieve-then-rerank (โจทย์ 3 หลัก)**
- ขั้น 1: retrieval จาก M4 ดึง 20 รหัสผู้สมัคร
- ขั้น 2: reranker (cross-encoder จาก WangchanBERTa หรือ multilingual model) ให้คะแนนคู่ (ข้อความ, ชื่อโรค)
- ข้อดี: รองรับรหัสหายากที่ไม่มีใน training set (long tail)

**7.4 Sequence labeling (ไม่บังคับ)**
- ติด tag segment บทบาท `immediate` / `underlying` ด้วย BiLSTM-CRF หรือ WangchanBERTa token classification จาก `ucod_span` ใน gold

**Notebook:** `notebooks/07_sequence_transformers.ipynb`

สิ่งที่ต้องส่ง: ผล S1–S4, WangchanBERTa, reranker ในตารางผล, ตารางเวลาฝึกและจำนวนพารามิเตอร์, ภาพ attention 3 ข้อความ (ถูก, ผิด, หลายภาวะ)

---

### M8: Ill-defined Detection, Underlying Cause และเว็บแอป

**8.1 ตรวจจับ ill-defined (RQ5)**
- Binary classifier (LR บน TF-IDF + feature กลไกการตาย / hedge / ความยาว) และเทียบกับกฎ keyword
- รายงานสัดส่วน ill-defined ใน gold และ F1

**8.2 เลือกสาเหตุพื้นฐาน (UCOD)**
- กฎ: segment หลังคำว่า `จาก` / `เนื่องจาก` → underlying, ตัดกลไกการตายออกถ้ามีภาวะอื่น
- เทียบกับโมเดล sequence labeling (7.4) วัด accuracy บน `ucod_span`

**8.3 Selective prediction (RQ6)**
- ใช้ความน่าจะเป็นจากโมเดลที่ดีที่สุด ตั้ง threshold แล้ววาด coverage–precision curve
- รายงานว่าที่ precision ≥ 95% ระบบให้รหัสอัตโนมัติได้กี่ %

**8.4 เว็บแอป Streamlit**

| แท็บ | ฟังก์ชัน | โมดูลที่ใช้ |
|---|---|---|
| ให้รหัส | วางข้อความ → แสดง chapter + top-5 รหัส 3 หลักพร้อมความมั่นใจ, ไฮไลต์สาเหตุพื้นฐาน, ธง ill-defined | M1, M5, M7, M8 |
| อธิบาย | คำที่มีผลต่อการทาย (น้ำหนัก LR หรือ attention) | M5, M7 |
| ค้นหาพจนานุกรม | พิมพ์ชื่อโรค → รหัสที่ใกล้ที่สุด (TF-IDF / sentence embedding) | M4 |
| ตรวจคำ / เติมคำ | แก้คำผิดและแนะนำคำถัดไปขณะพิมพ์ | M3 |
| Batch | อัปโหลด CSV → ดาวน์โหลดผลพร้อมรหัสและธงที่ต้องให้คนตรวจ | ทั้งหมด |

**Notebook:** `notebooks/08_evaluation_app.ipynb`

**หน้าจอแอป** (`streamlit run app/app.py`, ภาพจากการรันกับร่าง label)

| ให้รหัส | อธิบาย |
|---|---|
| ![ให้รหัส](docs/app_code.png) | ![อธิบาย](docs/app_explain.png) |
| **ตรวจคำ / เติมคำ** | **Batch** |
| ![ตรวจคำ](docs/app_spell.png) | ![Batch](docs/app_batch.png) |

แอปใช้ `src/predict.py` (`CodingPipeline`): preprocess (M1) → D1 (06) หัว chapter + หัวรหัส 3 หลัก → ตัวตรวจ ill-defined (8.1) → ธง "ต้องให้คนตรวจ" จาก threshold ใน `models/selective.json` (8.3) · B5 (04) ให้รหัส 4 หลักที่ใกล้ที่สุด

สิ่งที่ต้องส่ง: `app/app.py` ที่รันได้, ภาพหน้าจอใน README, ผล 8.1–8.3

---

## 10. ตารางผลการทดลอง

เก็บผลทุกการทดลองไว้ที่ `reports/results.csv` ตัวเลข test set กรอกเฉพาะโมเดลที่ผ่านการคัดเลือกจาก dev แล้วเท่านั้น

| รหัส | โมเดล | Feature / ข้อมูลฝึก | Dev Macro-F1 (chapter) | Dev Top-5 (3 หลัก) | Test Macro-F1 | Test Top-5 | เวลาฝึก | หมายเหตุ |
|---|---|---|---|---|---|---|---|---|
| B0 | Exact match | name_th | | | | | – | |
| B2 | TF-IDF char retrieval | name_th + code3_th | | | | | – | **baseline หลัก** |
| B3 | B2 + preprocess เต็ม | | | | | | – | |
| E3 | Logistic Regression | TF-IDF / weak | | | | | | |
| E4 | Logistic Regression | TF-IDF / weak + gold | | | | | | |
| E7 | LM classifier | bigram / weak | | | | | | |
| D4 | Embedding + MaxPool | FastText init | | | | | | |
| S1 | BiLSTM | Embedding | | | | | | |
| BERT | WangchanBERTa | SentencePiece | | | | | | |
| RR | Retrieve-then-rerank | B3 + cross-encoder | | | | | | |

---

## 11. แผนการทำงาน

| สัปดาห์ | งาน | Notebook ที่ต้องเสร็จ | Checkpoint |
|---|---|---|---|
| 1 | M0: เตรียมพจนานุกรม (เสร็จแล้ว), สุ่ม gold, เขียน guideline, เริ่มติด label · M1 เวอร์ชันแรก + tests | `00`, `01` (เวอร์ชันแรก) | CP1: `preprocess.py` + tests + guideline |
| 2 | ติด gold ต่อ + วัด κ · M2 EDA · อัปเดตพจนานุกรมคำผิด/ตัวย่อ · ตัดคำทั้ง corpus | `00` (κ), `01`, `02` | CP2: notebook EDA + รายงาน κ |
| 3 | M3 LM · M4 retrieval B0–B4 + FastText + sentence embedding | `03`, `04` | CP3: perplexity, Recall@k, ผล zero-shot |
| 4 | M5 weak label + E1–E7 + learning curve + error analysis · M6 D1–D4 | `05`, `06` | CP4: ตารางผล E, D |
| 5 | M7 BiLSTM, WangchanBERTa, reranker บน Colab | `07` | CP5: ตารางผลครบ + attention |
| 6 | M8 ill-defined, UCOD, selective prediction, แอป · **วัดผล test set ครั้งเดียว** · รายงาน + สไลด์ | `08` | ส่งงานสุดท้าย |

> การติด gold ใช้เวลามากที่สุด ให้เริ่มตั้งแต่สัปดาห์แรกและทำคู่ขนานกับโมดูลอื่น ลำดับ M1 → M2 ต้องมาก่อนเสมอ

---

## 12. โครงสร้าง repository

```
thai-cod-icd10/
├── data/                        # ⛔ ไม่ commit (อยู่ใน .gitignore)
│   ├── raw/
│   │   ├── gr_death_cut.xlsx
│   │   ├── db10-tm2012 update 13112013.xlsx
│   │   └── diagnosis.csv
│   ├── dictionary/
│   │   ├── icd10tm_2012_clean.csv
│   │   ├── icd10tm_th_en.csv
│   │   └── icd10tm_th_en_4char.csv
│   ├── lexicon/                 # spelling.csv, abbrev.csv, synonyms.csv (commit ได้ เพราะสร้างเอง)
│   ├── interim/                 # corpus.parquet (มีคอลัมน์ tokens)
│   ├── weak/                    # weak_labels.parquet
│   ├── gold/                    # to_annotate.csv, split_ids.csv, train.csv, dev.csv, test.csv
│   └── sample/                  # batch_example.csv (ข้อความตัวอย่างสำหรับแอป)
├── docs/
│   └── annotation_guideline.md
├── notebooks/                   # 1 notebook ต่อ 1 โมดูล (รายละเอียดในหัวข้อ 12.1)
│   ├── 00_data_dictionary.ipynb
│   ├── 01_preprocessing.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_language_model.ipynb
│   ├── 04_representation_retrieval.ipynb
│   ├── 05_weak_supervision_ml.ipynb
│   ├── 06_deep_learning.ipynb
│   ├── 07_sequence_transformers.ipynb
│   └── 08_evaluation_app.ipynb
├── src/
│   ├── config.py                # path และ seed กลาง
│   ├── prep_icd10tm.py          # M0
│   ├── build_icd_dict.py        # M0
│   ├── make_gold_sample.py      # M0
│   ├── preprocess.py            # M1
│   ├── lm.py                    # M3
│   ├── retrieval.py             # M4
│   ├── weak_label.py            # M5
│   ├── train_ml.py              # M5
│   ├── train_dl.py              # M6, M7
│   ├── ucod.py                  # M8
│   └── evaluate.py              # metrics + bootstrap CI
├── models/                      # ⛔ ไม่ commit ไฟล์ใหญ่
├── app/
│   └── app.py                   # Streamlit
├── reports/
│   ├── figures/
│   ├── results.csv
│   └── report.pdf
├── tests/
│   └── test_preprocess.py
├── requirements.txt             # ระบุเวอร์ชันทุกไลบรารี
├── .gitignore
└── README.md
```


### 12.1 รายการ notebook ทั้งหมด

1 โมดูล = 1 notebook รันตามลำดับเลข ทุก notebook import ฟังก์ชันจาก `src/` (ไม่เขียน preprocess ซ้ำ), ส่งข้อมูลต่อกันผ่านไฟล์ และบันทึกผลลง `reports/results.csv`

| Notebook | โมดูล | ทำอะไร | เอาต์พุตหลัก |
|---|---|---|---|
| `00_data_dictionary.ipynb` | M0 | อ่าน corpus, สร้างพจนานุกรม (`prep_icd10tm.py`, `build_icd_dict.py`), สุ่ม gold 1,500 + แบ่ง train/dev/test, วัด Cohen's κ | `corpus.parquet`, `icd10tm_th_en*.csv`, `data/gold/*.csv` |
| `01_preprocessing.ipynb` | M1 | พัฒนากฎ clean / แก้คำผิด / ตัวย่อ / แยกหลายสาเหตุ, เทียบ tokenizer, ตัดคำทั้ง corpus ครั้งเดียว | `data/lexicon/*.csv`, `corpus_tokens.parquet` |
| `02_eda.ipynb` | M2 | EDA corpus, ความครอบคลุมของพจนานุกรม, การกระจาย label ใน gold | กราฟ ≥ 6 รูป, สรุปข้อสังเกต |
| `03_language_model.ipynb` | M3 | char n-gram แก้คำผิด, word n-gram เติมคำ + perplexity | `models/char_lm.pkl`, `models/word_lm.pkl` |
| `04_representation_retrieval.ipynb` | M4 | baseline B0–B4, Word2Vec/FastText, sentence embedding ข้ามภาษา, Recall@k | `models/tfidf_retriever.joblib`, `models/fasttext.model` |
| `05_weak_supervision_ml.ipynb` | M5 (+3.3) | weak label, E1–E7 (รวม LM classifier จาก M3), learning curve, error analysis | `data/weak/weak_labels.parquet`, `models/lr_tfidf.joblib` |
| `06_deep_learning.ipynb` | M6 | D1–D4, learning curve | `models/d*.keras` |
| `07_sequence_transformers.ipynb` | M7 | BiLSTM/GRU + attention, WangchanBERTa **(Colab GPU)**, retrieve-then-rerank | `models/wangchanberta_chapter/`, `models/reranker/` |
| `08_evaluation_app.ipynb` | M8 | ill-defined, UCOD, selective prediction, **วัดผล test set ครั้งเดียว** + bootstrap CI, ภาพหน้าจอแอป | คอลัมน์ Test ใน `results.csv` |

> **มีแค่ `08_evaluation_app.ipynb` ที่เปิด `data/gold/test.csv` ได้**

---

## 13. การติดตั้งและการรัน

```bash
git clone https://github.com/<username>/thai-cod-icd10.git
cd thai-cod-icd10
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

วางไฟล์ข้อมูลใน `data/raw/` (ไม่อยู่ใน repo — ขอจากผู้ดูแลโปรเจกต์ / ดาวน์โหลดตามหัวข้อ 5) แล้วรัน

```bash
python src/prep_icd10tm.py          # → data/dictionary/icd10tm_2012_clean.csv
python src/build_icd_dict.py        # → data/dictionary/icd10tm_th_en*.csv
python src/make_gold_sample.py      # → data/gold/to_annotate.csv
pytest tests/                       # ทดสอบ preprocess
streamlit run app/app.py            # เปิดเว็บแอป (หา Google Drive อัตโนมัติบน Windows/macOS หรือตั้ง THAI_COD_DRIVE_ROOT)
python web/server.py                # เว็บ CODA ฉบับใช้งาน (ให้รหัส · พจนานุกรม · Batch · คิวตรวจ) ที่ http://127.0.0.1:8000 รายละเอียดใน web/README.md
```

ไลบรารีหลัก (`requirements.txt`): `pandas`, `openpyxl`, `pyarrow`, `pythainlp`, `rapidfuzz`, `scikit-learn`, `gensim`, `nltk`, `sentence-transformers`, `transformers`, `torch` หรือ `tensorflow`, `streamlit`, `matplotlib`, `pytest`

---

## 14. ข้อควรระวังในการทดลอง

- **Data leakage:** fit vectorizer, TextVectorization, Word2Vec/FastText, พจนานุกรมคำผิดที่สร้างจากข้อมูล และ threshold ของ weak label บนข้อมูลฝึก / dev เท่านั้น ห้ามใช้ข้อความใน `gold_test`
- **ตัด gold ออกจาก corpus** ก่อนฝึก embedding และก่อนสร้าง weak label
- **ประเมิน test set ครั้งเดียว** หลังเลือกโมเดลเสร็จ ถ้าดูผล test แล้วกลับไปปรับ test set จะไม่เป็นกลาง
- **Weak label ไม่ใช่ความจริง:** วัดผลทุกโมเดลบน gold เท่านั้น ห้ามรายงานความแม่นยำบน weak label เป็นผลหลัก
- **เทียบอย่างยุติธรรม:** ทุกโมเดลใช้ split และ preprocess เดียวกัน ถ้า WangchanBERTa ใช้ข้อมูลฝึกน้อยกว่าต้องระบุ
- **Reproducibility:** ตั้ง `random_state` / seed ทุกที่ บันทึกเวอร์ชันไลบรารีใน `requirements.txt`
- **ห้ามใส่ตัวเลขที่ไม่ได้รันจริงในรายงาน** ถ้าโมเดลไหนฝึกไม่ทัน ให้เขียนว่าไม่ได้ทำและเพราะอะไร

---

## 15. ข้อจำกัด จริยธรรม และลิขสิทธิ์

**ข้อจำกัด**
- ข้อมูลเป็นข้อความไม่ซ้ำ ไม่มีความถี่ ผลจึงไม่สะท้อนปริมาณงานจริงของผู้ให้รหัส
- ข้อความยาวสูงสุด 60 ตัวอักษร บางข้อความถูกตัดท้าย
- Gold ติดโดยนักศึกษา ไม่ใช่ผู้ให้รหัสมืออาชีพ (ลดความเสี่ยงด้วย κ และการตรวจของอาจารย์)
- ข้อความมีสาเหตุเดียวต่อราย ไม่มีบริบทอื่น (อายุ เพศ สถานที่ตาย) ซึ่งกฎการให้รหัสจริงบางข้อต้องใช้
- พจนานุกรมเป็น ICD-10-TM ปี 2012 อาจไม่มีรหัสที่ปรับปรุงภายหลัง (เช่น U07 COVID-19)

**จริยธรรมและความเป็นส่วนตัว**
- ข้อมูลการตายเป็นข้อมูลราชการ แม้มีเฉพาะข้อความสาเหตุการตาย ไม่มีตัวระบุบุคคล ก็ **ห้ามเผยแพร่ข้อมูลดิบ** ใน repo สาธารณะ
- ระบบเป็นเครื่องมือ **ช่วยแนะนำ** ผู้ให้รหัส ไม่ใช่ตัดสินแทน ข้อความที่ความมั่นใจต่ำต้องส่งให้คนตรวจเสมอ
- รายงานความลำเอียง: ตรวจว่าโมเดลแม่นต่างกันมากระหว่าง chapter หรือไม่ (เช่น แม่นกับอุบัติเหตุ แต่แย่กับโรคหายาก)

**ลิขสิทธิ์**
- ICD-10 เป็นลิขสิทธิ์ขององค์การอนามัยโลก (WHO), ICD-10-TM จัดทำโดยกระทรวงสาธารณสุข (หน้าเว็บ THCC ระบุ "All rights reserved")
- `diagnosis.csv` มาจาก repo `dev-ict-moph/standard-code` ซึ่งไม่มีไฟล์ LICENSE
- ใช้ในงานวิชาการได้ แต่ **ไม่ commit ไฟล์พจนานุกรมขึ้น GitHub** ให้เขียนวิธีดาวน์โหลดแทน และอ้างอิงแหล่งที่มาในรายงาน
- ถ้าจะเผยแพร่แอปหรือข้อมูลต่อสาธารณะ ต้องขออนุญาตเจ้าของข้อมูลและ THCC ก่อน

---

## 16. สถานะงาน

- [x] ได้ชุดข้อมูลหลัก `gr_death_cut.xlsx` (678,794 ข้อความ)
- [x] ดาวน์โหลดและทำความสะอาดฐานข้อมูล ICD-10-TM 2012 ของ THCC (`prep_icd10tm.py`)
- [x] รวมชื่อโรคภาษาไทยจากมาตรฐาน 43 แฟ้ม (`build_icd_dict.py`)
- [x] สุ่ม gold 1,500 ข้อความ (train 500 / dev 300 / test 700) + annotation guideline
- [ ] ติด label โดยแพทย์ + วัด κ — **ตอนนี้ใช้ร่าง label ของ Claude (`annotate_A.xlsx`) ผลทุกตัวเป็นผลชั่วคราว**
- [x] M1 `preprocess.py` v1.4 + tests · M2 EDA · M3 LM · M4 retrieval B0–B5 · M5 weak label + E1–E7 · M6 D1–D4 · M7 S1–S4, WangchanBERTa, reranker
- [x] M8 ill-defined, UCOD, selective prediction, วัด test (กับร่าง label), เว็บแอป `app/app.py`
- [ ] เมื่อได้ label จากแพทย์: รัน 00 Part D → 02 → 04–08 ใหม่ (08 วัด test ครั้งเดียว)

---

## 17. เอกสารอ้างอิง

**ข้อมูลและมาตรฐาน**
- ศูนย์มาตรฐานรหัสและข้อมูลสุขภาพแห่งชาติ (THCC), กองยุทธศาสตร์และแผนงาน กระทรวงสาธารณสุข. ฐานข้อมูลรหัส ICD-10-TM 2012 และ ICD-10-TM Volume 5: Standard Coding Guidelines (2017). http://www.thcc.or.th
- dev-ict-moph. *standard-code* (diagnosis.csv ตามมาตรฐาน 43 แฟ้ม). https://github.com/dev-ict-moph/standard-code
- World Health Organization. ICD-10 ClaML / tabular files. https://icdcdn.who.int/icd10/index.html

**คุณภาพข้อมูลสาเหตุการตายในไทย**
- Rao C, Porapakkham Y, et al. Verifying causes of death in Thailand: rationale and methods for empirical investigation. *Population Health Metrics* 2010;8:11. https://doi.org/10.1186/1478-7954-8-11
- Porapakkham Y, Rao C, et al. Estimated causes of death in Thailand, 2005: implications for health policy. *Population Health Metrics* 2010;8:14. https://doi.org/10.1186/1478-7954-8-14
- Polprasert W, Rao C, et al. Cause-of-death ascertainment for deaths that occur outside hospitals in Thailand: application of verbal autopsy methods. *Population Health Metrics* 2010;8:13. https://doi.org/10.1186/1478-7954-8-13

**การให้รหัส ICD อัตโนมัติ**
- Coutinho I, Correia GM, Martins B, Moreira A, Peralta-Santos A. ICD coding of death certificates with generative language models. *PLOS Digital Health* 2026. https://doi.org/10.1371/journal.pdig.0001245
- Ponthongmak W, Thammasudjarit R, McKay GJ, et al. Development and external validation of automated ICD-10 coding from discharge summaries using deep learning approaches. *Informatics in Medicine Unlocked* 2023.
- ICD-10-TM ontology. *Methods of Information in Medicine*. https://doi.org/10.3414/ME11-02-0024
- ณัฐชา ซาซุม. การเรียนรู้เชิงลึกสำหรับเข้ารหัสบัญชีการจำแนกโรคระหว่างประเทศ (ไอซีดี) จากบันทึกเวชระเบียนโดยใช้คลังข้อมูลภาษาไทยและภาษาอังกฤษ. วิทยานิพนธ์ จุฬาลงกรณ์มหาวิทยาลัย.

**เครื่องมือ**
- PyThaiNLP. https://github.com/PyThaiNLP/pythainlp
- WangchanBERTa (`airesearch/wangchanberta-base-att-spm-uncased`). https://huggingface.co/airesearch/wangchanberta-base-att-spm-uncased
- เอกสารประกอบการเรียน Natural Language Processing บทที่ 1–7 และ Final Project
