"""脚本共用：路径、随机种子、绘图样式（MATLAB 默认配色、全框、内向刻度、带框图例）、结果保存。"""
import json
import re
import pathlib
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# FIG_LANG=en：图里的中文按 fig_en.py 换成英文，存到 results/figures_en/（英文论文用）；默认中文版存 results/figures/
FIG_LANG = __import__("os").environ.get("FIG_LANG", "zh")
FIG = ROOT / ("figures_en" if FIG_LANG == "en" else "figures")
DATA = ROOT / "data"
FIG.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
SEED = 20261214
np.random.seed(SEED)

# Windows 下管道/重定向的默认编码可能是 cp1252 或 GBK：统一用 UTF-8 输出，打印中文不再崩溃
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# 字体：macOS 上额外注册 Word 自带的 SimSun/SimHei（它们不在系统字体目录里）；Windows/Linux 直接用系统字体
for d in [pathlib.Path("/Applications/Microsoft Word.app/Contents/Resources/DFonts"),
          pathlib.Path("/System/Library/Fonts/Supplemental"), pathlib.Path("C:/Windows/Fonts")]:
    for n in ("SimSun.ttf", "SimHei.ttf", "Times New Roman.ttf", "Times New Roman Italic.ttf",
              "Times New Roman Bold.ttf", "times.ttf", "simsun.ttc"):
        if (d / n).exists():
            font_manager.fontManager.addfont(str(d / n))
_AVAIL = {f.name for f in font_manager.fontManager.ttflist}
LATIN_FONT = next((f for f in ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "Liberation Serif"]
                   if f in _AVAIL), "DejaVu Serif")
CJK_FONT = next((f for f in ["SimSun", "Songti SC", "STSong", "Noto Serif CJK SC", "Source Han Serif SC",
                             "Noto Serif SC", "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Zen Hei",
                             "WenQuanYi Micro Hei", "Microsoft YaHei", "PingFang SC", "Heiti SC"]
                 if f in _AVAIL), None)
if CJK_FONT is None:
    print("[common] 未找到中文字体：图中中文会显示为方框（不影响数值结果）", file=sys.stderr)

C = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE", "#A2142F"]
TEXTW = 16.0 / 2.54

plt.rcParams.update({
    "font.family": [LATIN_FONT] + ([CJK_FONT] if CJK_FONT else []), "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 9.5, "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": .7, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.minor.visible": False, "lines.linewidth": 1.2, "mathtext.fontset": "stix",
    "axes.unicode_minus": False, "pdf.fonttype": 42, "savefig.dpi": 300,
    "legend.frameon": True, "legend.edgecolor": "#000000", "legend.fancybox": False,
    "legend.framealpha": 1.0, "axes.prop_cycle": matplotlib.cycler(color=C),
})


def _fix_text(fig):
    """mathtext 不支持字体回退：含公式且含中文的文字整体改用宋体渲染非公式部分；对数轴去掉次刻度标签。"""
    from matplotlib.text import Text
    from matplotlib.ticker import NullFormatter
    for t in fig.findobj(Text):
        s = t.get_text()
        if "$" in s and re.search("[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]", s):
            if CJK_FONT:
                t.set_fontfamily(CJK_FONT)
    for ax in fig.axes:
        if ax.get_xscale() == "log":
            ax.xaxis.set_minor_formatter(NullFormatter())
        if ax.get_yscale() == "log":
            ax.yaxis.set_minor_formatter(NullFormatter())


def _to_english(fig):
    """英文版：逐个文字对象按 fig_en 翻译；翻译后仍含中文就报错，不让中文漏进英文图。"""
    from matplotlib.text import Text
    from fig_en import translate, CJK
    left = []
    for t in fig.findobj(Text):
        s = t.get_text()
        if s and CJK.search(s):
            e = translate(s)
            t.set_text(e)
            t.set_fontfamily([LATIN_FONT])
            if CJK.search(e):
                left.append(e)
    if left:
        raise SystemExit(f"英文图里仍有中文：{left}")


def save(fig, name):
    if FIG_LANG == "en":
        _to_english(fig)
    _fix_text(fig)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def dump(name, obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            if np.iscomplexobj(o):
                return [[float(z.real), float(z.imag)] for z in o.ravel()] if np.any(o.imag) else o.real.tolist()
            return o.tolist()
        if isinstance(o, complex) or isinstance(o, np.complexfloating):
            return [float(o.real), float(o.imag)]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))
    # write_bytes：各平台都写 LF 换行，结果文件逐字节可比
    (DATA / f"{name}.json").write_bytes(json.dumps(obj, default=conv, ensure_ascii=False, indent=1).encode("utf-8"))


def load(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def outside_legend(ax, **kw):
    return ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0, **kw)
