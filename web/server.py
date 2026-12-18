"""เว็บ CODA: ผู้ช่วยให้รหัส ICD-10 จากสาเหตุการตายภาษาไทย

รัน (จากโฟลเดอร์ repo):
    .venv/bin/python web/server.py                 # เปิด http://127.0.0.1:8000 ให้อัตโนมัติ
    .venv/bin/python web/server.py --port 8080 --no-browser
    .venv/bin/python web/server.py --host 0.0.0.0  # ให้เครื่องอื่นในวง LAN เข้าได้ (ระวังเรื่องข้อมูลผู้ป่วย)

ใช้แพ็กเกจที่มีอยู่แล้วใน .venv (starlette + uvicorn มากับ streamlit) ไม่ต้องติดตั้งเพิ่ม
ต้องมีโมเดลจาก notebook 04–08 ในโฟลเดอร์ models/ (หา path อัตโนมัติจาก src/config.py หรือ env THAI_COD_DRIVE_ROOT)
ข้อมูลที่ผู้ใช้ยืนยัน/คิวตรวจ เก็บใน web/data/coda.sqlite3 (ไม่ขึ้น git)
"""

from __future__ import annotations

import os

# macOS: ต้อง import tensorflow ก่อน pandas/pyarrow ไม่งั้นค้างที่ mutex.cc (ปัญหาเดียวกับแอป Streamlit)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow  # noqa: E402,F401

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import urllib.parse  # noqa: E402
import webbrowser  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "src"))
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.concurrency import run_in_threadpool  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import FileResponse, JSONResponse, Response  # noqa: E402
from starlette.routing import Mount, Route  # noqa: E402
from starlette.staticfiles import StaticFiles  # noqa: E402

from service import REASON_TEXT, STATUS_TEXT, CodaService  # noqa: E402
from store import Store  # noqa: E402

DATA_DIR = Path(os.environ.get("CODA_DATA_DIR", HERE / "data"))
store = Store(DATA_DIR / "coda.sqlite3")
svc = CodaService(store, DATA_DIR / "cache")
UPLOADS: dict[str, pd.DataFrame] = {}
MAX_UPLOAD = 30 * 1024 * 1024
MAX_ROWS = 50_000


def ok(data, status: int = 200) -> JSONResponse:
    return JSONResponse(data, status_code=status)


def err(msg: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": msg}, status_code=status)


def need_ready():
    if not svc.state["ready"]:
        return err("ระบบกำลังโหลดโมเดล รอสักครู่", 503)
    return None


async def body(request: Request) -> dict:
    try:
        return await request.json()
    except Exception:  # noqa: BLE001
        return {}


def row_out(r: dict) -> dict:
    r = dict(r)
    r["candidates"] = json.loads(r.get("candidates") or "[]")
    r["reasons"] = [{"key": k, "label": REASON_TEXT.get(k, k)} for k in json.loads(r.get("reasons") or "[]")]
    r["status_label"] = STATUS_TEXT.get(r["status"], r["status"])
    r.pop("original", None)
    return r


# ====================================================================== หน้าเว็บ
async def index(_):
    return FileResponse(HERE / "static" / "index.html", headers={"Cache-Control": "no-cache"})


async def status(_):
    s = {k: v for k, v in svc.state.items() if k != "trace"}
    s["review_total"] = store.review_total()
    s["decisions_today"] = store.decisions_today()
    return ok(s)


# ====================================================================== ให้รหัส
async def code(request: Request):
    if (e := need_ready()):
        return e
    b = await body(request)
    text = str(b.get("text", ""))[:2000]
    r = (await run_in_threadpool(svc.analyze, [text]))[0]
    if b.get("explain", True) and r["status"] != "empty":
        r["explain"] = await run_in_threadpool(svc.explain, text, r["candidates"][0]["code3"])
        r["similar"] = await run_in_threadpool(svc.similar, text)
    return ok(r)


async def explain(request: Request):
    if (e := need_ready()):
        return e
    b = await body(request)
    return ok(await run_in_threadpool(svc.explain, str(b.get("text", "")), str(b.get("code3", ""))))


async def assist(request: Request):
    if (e := need_ready()):
        return e
    b = await body(request)
    return ok(await run_in_threadpool(svc.assist, str(b.get("text", ""))[:500]))


async def decide(request: Request):
    b = await body(request)
    code4, code3 = str(b.get("code4") or ""), str(b.get("code3") or "")
    if not (code4 or code3):
        return err("ไม่มีรหัส")
    row_id = b.get("row_id")
    prev = None
    if row_id:
        row = store.row(int(row_id))
        if not row:
            return err("ไม่พบแถวนี้", 404)
        prev = row["status"]
        store.update_row(int(row_id), status="confirmed", final_code=code4 or code3, final_source=b.get("source", "model"))
    did = store.add_decision(str(b.get("text", "")), code3 or code4[:3], code4, str(b.get("source", "model")),
                             int(row_id) if row_id else None, prev)
    return ok({"id": did, "decisions_today": store.decisions_today(), "review_total": store.review_total()})


async def undo(request: Request):
    did = int(request.path_params["did"])
    d = store.one("SELECT * FROM decisions WHERE id=?", (did,))
    if not d or d["undone"]:
        return err("เลิกทำไม่ได้", 404)
    store.exec("UPDATE decisions SET undone=1 WHERE id=?", (did,))
    if d["row_id"]:
        row = store.row(d["row_id"])
        prev = d["prev_status"] or "review"
        store.update_row(d["row_id"], status=prev, final_code=row["code4"] if prev == "auto" else None,
                         final_source="auto" if prev == "auto" else None)
    return ok({"undone": did, "decisions_today": store.decisions_today(), "review_total": store.review_total()})


async def decisions(_):
    return ok({"items": store.decisions(30), "today": store.decisions_today()})


async def to_queue(request: Request):
    """ส่งข้อความจากหน้าให้รหัสเข้าคิวตรวจ (งาน manual)"""
    if (e := need_ready()):
        return e
    b = await body(request)
    text = str(b.get("text", "")).strip()
    if not text:
        return err("ไม่มีข้อความ")
    r = (await run_in_threadpool(svc.analyze, [text]))[0]
    n = store.one("SELECT COALESCE(MAX(row_no),0)+1 n FROM rows WHERE job_id='manual'")["n"]
    row = svc.row_from_result(r, "manual", n, f"M{n:04d}", {"ข้อความ": text})
    asked = b.get("action") == "ask"
    row["status"] = "asked" if asked else "review"
    row["question"] = b.get("question") or None
    rid = store.add_rows([row])[0]
    return ok({"row_id": rid, "status": row["status"], "review_total": store.review_total()})


# ====================================================================== พจนานุกรม
async def dict_search(request: Request):
    if (e := need_ready()):
        return e
    qp = request.query_params
    res = await run_in_threadpool(svc.dict_search, qp.get("q", ""), qp.get("chapter", ""), qp.get("syn", "1") == "1",
                                  min(int(qp.get("limit", 30)), 100))
    return ok(res)


async def dict_code(request: Request):
    if (e := need_ready()):
        return e
    r = svc.dict_code(request.path_params["code"])
    return ok(r) if r else err("ไม่พบรหัสนี้", 404)


async def chapters(_):
    if (e := need_ready()):
        return e
    return ok(svc.chapters())


# ====================================================================== batch
async def batch_upload(request: Request):
    if (e := need_ready()):
        return e
    data = await request.body()
    name = urllib.parse.unquote(request.headers.get("x-filename", "upload.xlsx"))
    if not data:
        return err("ไฟล์ว่าง")
    if len(data) > MAX_UPLOAD:
        return err("ไฟล์ใหญ่เกิน 30 MB")
    try:
        df = await run_in_threadpool(svc.read_table, data, name)
    except Exception as ex:  # noqa: BLE001
        return err(f"อ่านไฟล์ไม่ได้: {ex}")
    if df.empty:
        return err("ไม่พบข้อมูลในไฟล์")
    if len(df) > MAX_ROWS:
        return err(f"ไฟล์มี {len(df):,} แถว เกินที่รองรับ ({MAX_ROWS:,} แถวต่อไฟล์)")
    df.columns = [str(c) for c in df.columns]
    jid = svc.new_job_id()
    UPLOADS[jid] = df
    store.create_job(jid, name, len(df), list(df.columns))
    tcol, icol = svc.guess_columns(df)
    return ok({"job_id": jid, "filename": name, "n_rows": len(df), "columns": list(df.columns),
               "text_col": tcol, "id_col": icol, "preview": df.head(5).to_dict(orient="records"),
               "bytes": len(data)})


async def batch_start(request: Request):
    jid = request.path_params["jid"]
    b = await body(request)
    df = UPLOADS.get(jid)
    if df is None:
        return err("ไม่พบไฟล์ที่อัปโหลด (เซิร์ฟเวอร์อาจเริ่มใหม่) กรุณาอัปโหลดอีกครั้ง", 404)
    tcol, icol = b.get("text_col"), b.get("id_col") or ""
    if tcol not in df.columns:
        return err("เลือกคอลัมน์ข้อความก่อน")
    threading.Thread(target=svc.run_batch, args=(jid, df, tcol, icol if icol in df.columns else ""), daemon=True).start()
    return ok({"job_id": jid, "status": "running"})


async def batch_cancel(request: Request):
    svc.jobs_cancel.add(request.path_params["jid"])
    return ok({"cancelling": True})


async def batch_status(request: Request):
    jid = request.path_params["jid"]
    job = store.job(jid)
    if not job:
        return err("ไม่พบงานนี้", 404)
    job["columns"] = json.loads(job["columns"] or "[]")
    job["counts"] = store.counts(jid)
    job["preview"] = [row_out(r) for r in store.q("SELECT * FROM rows WHERE job_id=? ORDER BY row_no LIMIT 5", (jid,))]
    if job["status"] == "running" and job["n_done"] and job["started_at"]:
        rate = job["n_done"] / max(time.time() - job["started_at"], 0.1)
        job["eta_seconds"] = round((job["n_total"] - job["n_done"]) / max(rate, 0.01))
    job["tau_chapter"] = svc.pipe.sel["tau_chapter"] if svc.pipe else None
    return ok(job)


async def jobs(_):
    out = []
    for j in store.jobs():
        j["counts"] = store.counts(j["id"])
        j.pop("columns", None)
        out.append(j)
    return ok(out)


async def batch_export(request: Request):
    jid = request.path_params["jid"]
    if not store.job(jid):
        return err("ไม่พบงานนี้", 404)
    data = await run_in_threadpool(svc.export_job, jid)
    job = store.job(jid)
    stem = Path(job["filename"] or "coda").stem if jid != "manual" else "คิวรายข้อความ"
    fname = urllib.parse.quote(f"{stem}_CODA_{time.strftime('%Y%m%d-%H%M')}.xlsx")
    return Response(data, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{fname}"})


# ====================================================================== คิวตรวจ
async def queue_rows(request: Request):
    qp = request.query_params
    jid = qp.get("job", "")
    where, args = ["1=1"], []
    if jid:
        where.append("job_id=?"); args.append(jid)
    st = qp.get("status", "review")
    if st == "done":
        where.append("status IN ('confirmed')")
    elif st != "all":
        where.append("status=?"); args.append(st)
    if qp.get("reason"):
        where.append("reasons LIKE ?"); args.append(f'%"{qp.get("reason")}"%')
    if qp.get("chapter"):
        where.append("chapter=?"); args.append(qp.get("chapter"))
    if qp.get("q"):
        where.append("(text LIKE ? OR ext_id LIKE ? OR code3 LIKE ?)"); args += [f"%{qp.get('q')}%"] * 3
    size = min(int(qp.get("size", 20)), 200)
    page = max(int(qp.get("page", 1)), 1)
    w = " AND ".join(where)
    total = store.one(f"SELECT COUNT(*) n FROM rows WHERE {w}", args)["n"]
    rows = store.q(f"SELECT * FROM rows WHERE {w} ORDER BY job_id, row_no LIMIT ? OFFSET ?", (*args, size, (page - 1) * size))
    counts = store.counts(jid) if jid else {}
    chs = [r["chapter"] for r in store.q(f"SELECT DISTINCT chapter FROM rows WHERE {'job_id=?' if jid else '1=1'}", (jid,) if jid else ())]
    return ok({"rows": [row_out(r) for r in rows], "total": total, "page": page, "size": size, "counts": counts,
               "chapters": sorted([c for c in chs if c]), "review_total": store.review_total()})


async def queue_row(request: Request):
    if (e := need_ready()):
        return e
    r = store.row(int(request.path_params["rid"]))
    if not r:
        return err("ไม่พบแถวนี้", 404)
    out = row_out(r)
    res = (await run_in_threadpool(svc.analyze, [r["text"]]))[0]
    out["analysis"] = res
    out["reasons"] = res["reasons"] if r["status"] in ("review", "asked") else out["reasons"]
    return ok(out)


async def queue_action(request: Request):
    b = await body(request)
    ids = [int(x) for x in b.get("row_ids", [])]
    action = b.get("action")
    if not ids:
        return err("ไม่ได้เลือกแถว")
    did = None
    for rid in ids:
        row = store.row(rid)
        if not row:
            continue
        if action == "confirm":
            code_ = b.get("code") or row["code4"]
            did = store.add_decision(row["text"], code_[:3], code_, b.get("source", "model"), rid, row["status"])
            store.update_row(rid, status="confirmed", final_code=code_, final_source=b.get("source", "model"))
        elif action == "ask":
            store.update_row(rid, status="asked", question=b.get("question") or row["question"])
        elif action == "reopen":
            store.update_row(rid, status="review", final_code=None, final_source=None)
    return ok({"done": len(ids), "decision_id": did, "review_total": store.review_total()})


# ====================================================================== แอป
@contextlib.asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=svc.load, daemon=True).start()
    yield


routes = [
    Route("/", index),
    Route("/api/status", status),
    Route("/api/code", code, methods=["POST"]),
    Route("/api/explain", explain, methods=["POST"]),
    Route("/api/assist", assist, methods=["POST"]),
    Route("/api/decisions", decide, methods=["POST"]),
    Route("/api/decisions", decisions, methods=["GET"]),
    Route("/api/decisions/{did:int}/undo", undo, methods=["POST"]),
    Route("/api/queue", to_queue, methods=["POST"]),
    Route("/api/queue/rows", queue_rows),
    Route("/api/queue/rows/{rid:int}", queue_row),
    Route("/api/queue/action", queue_action, methods=["POST"]),
    Route("/api/dict/search", dict_search),
    Route("/api/dict/code/{code}", dict_code),
    Route("/api/dict/chapters", chapters),
    Route("/api/jobs", jobs),
    Route("/api/batch/upload", batch_upload, methods=["POST"]),
    Route("/api/batch/{jid}", batch_status),
    Route("/api/batch/{jid}/start", batch_start, methods=["POST"]),
    Route("/api/batch/{jid}/cancel", batch_cancel, methods=["POST"]),
    Route("/api/batch/{jid}/export", batch_export),
    Mount("/static", StaticFiles(directory=HERE / "static"), name="static"),
]
app = Starlette(routes=routes, lifespan=lifespan)


def main():
    ap = argparse.ArgumentParser(description="เว็บ CODA ผู้ช่วยให้รหัส ICD-10")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    import uvicorn
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '::') else a.host}:{a.port}"
    print(f"\n  CODA กำลังเริ่ม → {url}\n  (หน้าเว็บจะแสดงสถานะระหว่างโหลดโมเดล ราว 20–60 วินาที · กด Ctrl+C เพื่อปิด)\n")
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
