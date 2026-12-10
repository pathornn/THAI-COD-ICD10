"""ตัวช่วยวาดกราฟ: ตั้งฟอนต์ไทย + สไตล์กลางของโปรเจกต์"""

import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

THAI_FONTS = ["Sarabun", "TH Sarabun New", "Noto Sans Thai", "Leelawadee UI", "Leelawadee",
              "Tahoma", "Loma", "Garuda", "Norasi", "Kinnari", "Umpush", "Waree"]

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
           "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]


def _available():
    return {f.name for f in font_manager.fontManager.ttflist}


def setup_thai_font(verbose: bool = True) -> str | None:
    """เลือกฟอนต์ไทยที่มีในเครื่อง ถ้าอยู่บน Colab และไม่มี จะติดตั้ง fonts-thai-tlwg ให้"""
    name = next((f for f in THAI_FONTS if f in _available()), None)
    if name is None and "google.colab" in sys.modules:
        subprocess.run("apt-get -qq install -y fonts-thai-tlwg > /dev/null", shell=True, check=False)
        for p in Path("/usr/share/fonts").rglob("*.[ot]tf"):
            if any(k in p.name for k in ("Loma", "Garuda", "Norasi", "Kinnari")):
                font_manager.fontManager.addfont(str(p))
        name = next((f for f in THAI_FONTS if f in _available()), None)
    if name:
        # DejaVu Sans ก่อน: ตัวเลข/เครื่องหมายลบบนแกน log (10⁻³) มาจาก DejaVu ส่วนอักษรไทย matplotlib ≥ 3.6 ดึงจากฟอนต์ไทยให้เอง
        mpl.rcParams["font.family"] = ["DejaVu Sans", name]
    mpl.rcParams.update({
        "axes.unicode_minus": False,
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
    })
    if verbose:
        print("Thai font:", name or "ไม่พบ (ตัวอักษรไทยในกราฟอาจเป็นสี่เหลี่ยม)")
    return name


def save(fig, path, dpi: int = 150):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")


def barh(ax, labels, values, color=PALETTE[0], fmt="{:,.0f}", title=None, xlabel=None):
    """bar แนวนอนเรียงจากมากไปน้อย พร้อมตัวเลขท้ายแท่ง"""
    labels, values = list(labels)[::-1], list(values)[::-1]
    bars = ax.barh(labels, values, color=color)
    vmax = max(values) if values else 0
    for b, v in zip(bars, values):
        ax.text(b.get_width() + vmax * 0.01, b.get_y() + b.get_height() / 2, fmt.format(v),
                va="center", fontsize=8)
    ax.set_xlim(0, vmax * 1.15 if vmax else 1)
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    return ax
