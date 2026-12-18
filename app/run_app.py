"""เปิดแอปบน macOS: import tensorflow ก่อน streamlit/pyarrow เพื่อกัน deadlock (mutex.cc Lock blocking)

รัน:  python app/run_app.py   (ส่ง option เพิ่มได้ เช่น --server.port 8502)
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow  # noqa: E402,F401

from streamlit.web import cli  # noqa: E402

app = str(Path(__file__).resolve().parent / "app.py")
sys.argv = ["streamlit", "run", app, *sys.argv[1:]]
sys.exit(cli.main())
