"""ที่เก็บข้อมูลของเว็บ CODA (SQLite ไฟล์เดียว ไม่ต้องติดตั้งอะไรเพิ่ม)

ตาราง
  jobs       งาน batch หนึ่งไฟล์ หรือ "manual" สำหรับข้อความที่ส่งเข้าคิวจากหน้าให้รหัส
  rows       ผลของแต่ละข้อความ + สถานะ (auto / review / asked / confirmed / empty) + รหัสสุดท้าย
  decisions  ประวัติการยืนยันรหัส (เลิกทำได้)
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, filename TEXT, created_at REAL, status TEXT,
  n_total INTEGER DEFAULT 0, n_done INTEGER DEFAULT 0, text_col TEXT, id_col TEXT,
  columns TEXT, error TEXT, started_at REAL, finished_at REAL
);
CREATE TABLE IF NOT EXISTS rows (
  id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL, row_no INTEGER, ext_id TEXT, text TEXT,
  underlying TEXT, chapter TEXT, chapter_prob REAL, code3 TEXT, code3_prob REAL, code4 TEXT, code4_name TEXT,
  dict_code4 TEXT, dict_name TEXT, candidates TEXT, reasons TEXT, ill_defined INTEGER, auto INTEGER,
  status TEXT, final_code TEXT, final_source TEXT, question TEXT, original TEXT, updated_at REAL
);
CREATE INDEX IF NOT EXISTS rows_job ON rows(job_id, status);
CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT, code3 TEXT, code4 TEXT, source TEXT, row_id INTEGER,
  prev_status TEXT, created_at REAL, undone INTEGER DEFAULT 0
);
"""

ROW_FIELDS = ("job_id", "row_no", "ext_id", "text", "underlying", "chapter", "chapter_prob", "code3", "code3_prob",
              "code4", "code4_name", "dict_code4", "dict_name", "candidates", "reasons", "ill_defined", "auto",
              "status", "final_code", "final_source", "question", "original", "updated_at")


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self.lock:
            self.db.executescript(SCHEMA)
            self.db.execute("INSERT OR IGNORE INTO jobs(id, kind, filename, created_at, status) VALUES "
                            "('manual', 'manual', 'ข้อความที่ส่งจากหน้าให้รหัส', ?, 'done')", (time.time(),))
            # งานที่ค้างตอนปิดเซิร์ฟเวอร์ → ทำต่อไม่ได้ ให้ผู้ใช้เริ่มใหม่
            self.db.execute("UPDATE jobs SET status='stopped', error='เซิร์ฟเวอร์ปิดระหว่างประมวลผล' WHERE status='running'")
            self.db.commit()

    # ------------------------------------------------------------------ jobs
    def q(self, sql: str, args=()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def one(self, sql: str, args=()) -> dict | None:
        r = self.q(sql, args)
        return r[0] if r else None

    def exec(self, sql: str, args=()) -> int:
        with self.lock:
            cur = self.db.execute(sql, args)
            self.db.commit()
            return cur.lastrowid

    def create_job(self, job_id: str, filename: str, n_total: int, columns: list[str]):
        self.exec("INSERT INTO jobs(id, kind, filename, created_at, status, n_total, columns) VALUES (?,?,?,?,?,?,?)",
                  (job_id, "batch", filename, time.time(), "uploaded", n_total, json.dumps(columns, ensure_ascii=False)))

    def job(self, job_id: str) -> dict | None:
        return self.one("SELECT * FROM jobs WHERE id=?", (job_id,))

    def update_job(self, job_id: str, **kw):
        if kw:
            cols = ", ".join(f"{k}=?" for k in kw)
            self.exec(f"UPDATE jobs SET {cols} WHERE id=?", (*kw.values(), job_id))

    def jobs(self) -> list[dict]:
        return self.q("SELECT j.*, (SELECT COUNT(*) FROM rows r WHERE r.job_id=j.id AND r.status='review') AS n_review "
                      "FROM jobs j WHERE j.kind='manual' OR j.status!='uploaded' ORDER BY (j.kind='manual'), j.created_at DESC")

    # ------------------------------------------------------------------ rows
    def add_rows(self, rows: list[dict]) -> list[int]:
        ids = []
        with self.lock:
            for r in rows:
                vals = [r.get(f) for f in ROW_FIELDS]
                cur = self.db.execute(f"INSERT INTO rows({', '.join(ROW_FIELDS)}) VALUES ({', '.join('?' * len(ROW_FIELDS))})", vals)
                ids.append(cur.lastrowid)
            self.db.commit()
        return ids

    def delete_rows(self, job_id: str):
        self.exec("DELETE FROM rows WHERE job_id=?", (job_id,))

    def row(self, row_id: int) -> dict | None:
        return self.one("SELECT * FROM rows WHERE id=?", (row_id,))

    def update_row(self, row_id: int, **kw):
        kw["updated_at"] = time.time()
        cols = ", ".join(f"{k}=?" for k in kw)
        self.exec(f"UPDATE rows SET {cols} WHERE id=?", (*kw.values(), row_id))

    def counts(self, job_id: str) -> dict:
        c = {r["status"]: r["n"] for r in self.q("SELECT status, COUNT(*) n FROM rows WHERE job_id=? GROUP BY status", (job_id,))}
        c["total"] = sum(c.values())
        # ข้อความที่เคยต้องตรวจ (ไม่ว่าตอนนี้ตรวจแล้วหรือยัง) = ทุกแถวที่ไม่ใช่ auto และไม่ใช่ข้อความว่าง
        c["needed_review"] = self.one("SELECT COUNT(*) n FROM rows WHERE job_id=? AND auto=0 AND status!='empty'", (job_id,))["n"]
        return c

    def review_total(self) -> int:
        return self.one("SELECT COUNT(*) n FROM rows WHERE status='review'")["n"]

    # ------------------------------------------------------------------ decisions
    def add_decision(self, text: str, code3: str, code4: str, source: str, row_id: int | None, prev_status: str | None) -> int:
        return self.exec("INSERT INTO decisions(text, code3, code4, source, row_id, prev_status, created_at) VALUES (?,?,?,?,?,?,?)",
                         (text, code3, code4, source, row_id, prev_status, time.time()))

    def decisions(self, limit: int = 20) -> list[dict]:
        return self.q("SELECT * FROM decisions WHERE undone=0 ORDER BY id DESC LIMIT ?", (limit,))

    def decisions_today(self) -> int:
        start = time.mktime(time.localtime()[:3] + (0, 0, 0, 0, 0, -1))
        return self.one("SELECT COUNT(*) n FROM decisions WHERE undone=0 AND created_at>=?", (start,))["n"]
