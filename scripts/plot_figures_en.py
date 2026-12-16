#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication-grade English figures for the SLIP foot-placement optimal-control study.

Reads ``data/all_results.json`` and writes ``figures_en/fig01..fig10`` as vector PDF
(TrueType / Type 42 fonts) and 300-DPI PNG. Every numerical callout is computed from
the JSON at plot time; the script performs no re-simulation or fitting.

Built-in audits (run on every figure before saving):
  * no CJK characters and no rubric/meta tokens in any rendered string;
  * no figure-level suptitle;
  * no pairwise overlap between text, annotation and legend bounding boxes;
  * no text extending beyond the figure canvas.

Usage:
    optimal_control_case4/.venv/bin/python optimal_control_case4/scripts/plot_figures_en.py
"""

from __future__ import annotations

import itertools
import json
import logging
import re
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.text import Annotation, Text
from matplotlib.ticker import FixedFormatter, FuncFormatter, LogLocator, NullFormatter

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "all_results.json"
FIG_DIR = ROOT / "figures_en"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Strict font / glyph warning capture
# ----------------------------------------------------------------------------
_LOG_WARNINGS: list[str] = []


class _WarningCollector(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:  # pragma: no cover
        if record.levelno >= logging.WARNING:
            _LOG_WARNINGS.append(record.getMessage())


logging.getLogger("matplotlib").addHandler(_WarningCollector())

# ----------------------------------------------------------------------------
# Refined colour-blind-safe palette (navy / teal / coral / amber / slate)
# ----------------------------------------------------------------------------
C_DEEP = "#1B3B6F"   # navy
C_SLATE = "#264653"  # slate
C_TEAL = "#2A9D8F"   # teal
C_GOLD = "#E9C46A"   # gold
C_AMBER = "#D97706"  # amber
C_CORAL = "#E76F51"  # coral: proposed method / friction limit
C_RED = "#D95D39"    # failure region
C_SKY = "#0072B2"    # Okabe-Ito blue
C_SKY_L = "#56B4E9"  # Okabe-Ito sky blue
C_GREY = "#7F8C8D"   # baseline grey
C_GREY_L = "#B0BEC5" # light reference grey

BOLD = "bold"

# ----------------------------------------------------------------------------
# Global rcParams
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
    "axes.unicode_minus": True,
    "mathtext.fontset": "stixsans",
    "mathtext.default": "it",
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.06,
    "figure.constrained_layout.w_pad": 0.06,
    "figure.constrained_layout.hspace": 0.06,
    "figure.constrained_layout.wspace": 0.06,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#3A3A3A",
    "axes.labelsize": 9.5,
    "axes.labelcolor": "#1A1A1A",
    "axes.titlesize": 10.0,
    "axes.titleweight": BOLD,
    "axes.titlepad": 5.0,
    "axes.grid": True,
    "grid.color": "#8A8A8A",
    "grid.alpha": 0.18,
    "grid.linewidth": 0.55,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.color": "#3A3A3A",
    "ytick.color": "#3A3A3A",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "legend.fontsize": 8.0,
    "legend.frameon": True,
    "legend.framealpha": 0.90,
    "legend.edgecolor": "#CCCCCC",
    "legend.fancybox": False,
    "legend.borderpad": 0.35,
    "legend.labelspacing": 0.32,
    "legend.handlelength": 1.8,
    "legend.handletextpad": 0.55,
    "legend.borderaxespad": 0.4,
    "lines.linewidth": 1.6,
    "lines.markersize": 4.0,
    "lines.markeredgewidth": 0.8,
    "savefig.dpi": 300,
    "savefig.bbox": None,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ANN_FS = 7.6   # in-panel annotation font size
SUB_FS = 10.0  # panel title font size

# ----------------------------------------------------------------------------
# Number formatting (consistent 4 significant figures)
# ----------------------------------------------------------------------------


def sig(v, n: int = 4, signed: bool = False) -> str:
    """Return ``v`` with ``n`` significant figures as a mathtext-safe string.

    Values in [1e-3, 1e4) are written positionally; others as m x 10^e.
    The returned string is intended to be placed inside ``$...$``.
    """
    v = float(v)
    sign = "+" if (signed and v > 0) else ""
    if v == 0.0 or not np.isfinite(v):
        return sign + "0"
    e = int(np.floor(np.log10(abs(v))))
    mant = v / 10.0 ** e
    if round(abs(mant), n - 1) >= 10.0:
        e += 1
        mant /= 10.0
    if -3 <= e < 4:
        dec = max(n - 1 - e, 0)
        return sign + f"{v:.{dec}f}"
    return sign + rf"{mant:.{n - 1}f}\times10^{{{e}}}"


def pct(frac, n: int = 4, signed: bool = False) -> str:
    """Fraction -> percentage string with ``n`` significant figures (mathtext)."""
    return sig(frac * 100.0, n, signed) + r"\%"


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------


def arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def soft_box(fc: str = "white", alpha: float = 0.88, ec: str = "#D5D5D5"):
    return dict(boxstyle="round,pad=0.26", facecolor=fc, alpha=alpha,
                edgecolor=ec, linewidth=0.5)


def log_ax(ax, axis: str = "y") -> None:
    """Clean log-axis minor ticks."""
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(LogLocator(base=10.0, numticks=14))
    target.set_minor_locator(LogLocator(base=10.0, subs=tuple(np.arange(2, 10) * 0.1),
                                        numticks=14))
    target.set_minor_formatter(NullFormatter())


def twin(ax):
    """Right-hand twin axis drawn *below* the primary axes, so that callout boxes
    and legends hosted on the primary axes are never covered by twin-axis data."""
    t = ax.twinx()
    t.spines["top"].set_visible(False)
    t.spines["right"].set_visible(True)
    t.grid(False)
    ax.set_zorder(t.get_zorder() + 1)
    ax.patch.set_visible(False)
    return t


def merged_legend(ax_main, ax_twin, **kw):
    h1, l1 = ax_main.get_legend_handles_labels()
    h2, l2 = ax_twin.get_legend_handles_labels()
    return ax_main.legend(h1 + h2, l1 + l2, **kw)


def spring_path(p0, p1, n_coils: int = 7, width: float = 0.030, lead: float = 0.16):
    """Zig-zag spring between p0 (foot) and p1 (CoM)."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    L = float(np.hypot(*d))
    if L < 1e-12:
        return np.array([p0[0]]), np.array([p0[1]])
    u = d / L
    nrm = np.array([-u[1], u[0]])
    s_start, s_end = lead * L, (1.0 - lead) * L
    pts = [p0, p0 + u * s_start]
    m = 2 * n_coils
    for i in range(1, m):
        s = s_start + (s_end - s_start) * i / m
        pts.append(p0 + u * s + nrm * width * (1 if i % 2 else -1))
    pts += [p0 + u * s_end, p1]
    P = np.array(pts)
    return P[:, 0], P[:, 1]


# ----------------------------------------------------------------------------
# Rendered-text audit (language, meta-narration, collisions)
# ----------------------------------------------------------------------------
_CJK = re.compile("[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef\u3000-\u303f]")
_META = re.compile(r"(\bL[123]\b|L2\s*\(|L3\.|Mini-?Case|Innovation|Assignment|"
                   r"Case\s*4|Homework|\bOurs\b|\(ours\))", re.IGNORECASE)
AUDIT: dict[str, dict] = {}


def _texts(fig):
    out = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        out.append(t)
    return out


def audit_figure(fig, name: str) -> dict:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    issues = {"cjk": [], "meta": [], "suptitle": fig._suptitle is not None,
              "overlap": [], "outside": []}

    texts = _texts(fig)
    for t in texts:
        s = t.get_text()
        if _CJK.search(s):
            issues["cjk"].append(s)
        if _META.search(s):
            issues["meta"].append(s)

    # Boxes for collision checks: free-standing texts/annotations (not inside a
    # legend, not tick labels) + whole legend frames + axis labels + titles.
    legend_texts = set()
    boxes = []
    for lg in fig.findobj(Legend):
        if not lg.get_visible():
            continue
        legend_texts.update(lg.get_texts())
        if lg.get_title().get_text():
            legend_texts.add(lg.get_title())
        boxes.append(("legend", lg.get_window_extent(r)))
    tick_labels = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            tick_labels.update(axis.get_ticklabels(which="both"))
    for t in texts:
        if t in legend_texts or t in tick_labels:
            continue
        if t.get_figure() is None:
            continue
        bb = t.get_window_extent(r)
        if isinstance(t, Annotation) and t.get_bbox_patch() is not None:
            bb = t.get_bbox_patch().get_window_extent(r)
        if bb.width < 1 or bb.height < 1:
            continue
        boxes.append((t.get_text().replace("\n", " ")[:48], bb))
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
            issues["outside"].append(t.get_text()[:48])

    # Contour labels are inline by construction -> skip (they live inside axes).
    for (n1, b1), (n2, b2) in itertools.combinations(boxes, 2):
        ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
        iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        if ix > 1.0 and iy > 1.0:
            issues["overlap"].append(f"[{n1}] x [{n2}] ({ix:.0f}x{iy:.0f} px)")

    # Tick labels vs free texts/legends (same axes region)
    for ax in fig.axes:
        for tl in itertools.chain(ax.xaxis.get_ticklabels(), ax.yaxis.get_ticklabels()):
            if not tl.get_visible() or not tl.get_text().strip():
                continue
            bt = tl.get_window_extent(r)
            for n1, b1 in boxes:
                ix = min(b1.x1, bt.x1) - max(b1.x0, bt.x0)
                iy = min(b1.y1, bt.y1) - max(b1.y0, bt.y0)
                if ix > 1.0 and iy > 1.0:
                    issues["overlap"].append(f"[tick {tl.get_text()}] x [{n1}]")
    AUDIT[name] = issues
    return issues


_DELIM = re.compile(r"(?<!\\)([()\[\]|])|\\([{}])")
_UNARY = re.compile(r"((?:^|\\mathrm\{(?:[(\[]|\\\{)\}|,)(?:\s|\\[,;:! ])*)([-+])")


def upright_delims(s: str) -> str:
    """Typeset ( ) [ ] { } | upright inside $...$ (the italic math default would
    otherwise slant them, e.g. '[' rendering like an integral sign)."""
    parts = s.split("$")
    for i in range(1, len(parts), 2):
        seg = _DELIM.sub(
            lambda m: r"\mathrm{" + (m.group(1) or "\\" + m.group(2)) + "}", parts[i])
        # a sign right after an opening delimiter or a comma is unary, not binary
        seg = _UNARY.sub(lambda m: m.group(1) + "{" + m.group(2) + "}", seg)
        parts[i] = seg
    return "$".join(parts)


def polish(fig) -> None:
    titles = set()
    for ax in fig.axes:
        titles.update((ax.title, ax._left_title, ax._right_title))
    for ax in fig.axes:  # fixed tick labels are regenerated at draw time
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if isinstance(fmt, FixedFormatter):
                fmt.seq = [upright_delims(x) for x in fmt.seq]
            elif isinstance(fmt, FuncFormatter) and not getattr(fmt, "_upright", False):
                orig = fmt.func
                fmt.func = lambda x, pos=None, o=orig: upright_delims(o(x, pos))
                fmt._upright = True
    for t in fig.findobj(Text):
        s = t.get_text()
        if "$" not in s or s.count("$") % 2:
            continue
        t.set_text(upright_delims(s))
        # mathtext is not emboldened; avoid mixed-weight callouts (titles excepted)
        if t not in titles and t.get_fontweight() in ("bold", 700):
            t.set_fontweight("normal")


def save(fig, name: str) -> None:
    polish(fig)
    audit_figure(fig, name)
    pdf = FIG_DIR / f"{name}.pdf"
    png = FIG_DIR / f"{name}.png"
    fig.savefig(pdf, format="pdf", metadata={"Creator": "matplotlib", "Title": name})
    fig.savefig(png, format="png", dpi=300)
    plt.close(fig)
    print(f"  [ok] {pdf.name:<52s} {pdf.stat().st_size/1024:8.1f} KB")
    print(f"  [ok] {png.name:<52s} {png.stat().st_size/1024:8.1f} KB")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
with DATA_PATH.open("r", encoding="utf-8") as fh:
    D = json.load(fh)

E1 = D["exp1_periodic_orbit"]
E2 = D["exp2_linearization_saltation_energy_mode"]
E3 = D["exp3_dare_dual_track_shooting_nonlinear"]
E4 = D["exp4_sampling_time_analysis"]
E5 = D["exp5_given_step_time_analytic_lqr"]
E6 = D["exp6_friction_cone_adfc_mpc"]
E7 = D["exp7_constrained_lqr_vs_mpc"]
E8 = D["exp8_terrain_passive_vs_actuated"]
E9 = D["exp9_discrete_vs_continuous_lqr"]

PAR = E1["params"]
PO = E1["periodic_orbit"]
L0 = PAR["l0_m"]
M = PAR["m_kg"]
G = PAR["g"]
K_NOM = PAR["k_N_per_m"]
VX_STAR = PAR["vx_star_m_s"]
YA_STAR = PAR["y_apex_star_m"]
EPS_MACH = D["meta"]["machine_epsilon"]

LBL_ADFC = "ADFC-MPC (Proposed)"
LBL_ACT = "Active 2-Input (Proposed)"
LBL_PAS = "Passive 1-Input"


# ============================================================================
# Figure 1 - SLIP schematic / nominal orbit / GRFs & friction ratio / energy
# ============================================================================
def fig01() -> None:
    tr = E1["traj_rk4"]
    trs = E1["traj_scipy_dop853"]
    t, x, y = arr(tr["t"]), arr(tr["x"]), arr(tr["y"])
    leg, Fx, Fz = arr(tr["l"]), arr(tr["Fx"]), arr(tr["Fz"])
    fr = arr(tr["friction_ratio"])
    ph = np.asarray(tr["phase"], dtype=int)

    alpha = PO["alpha_star_rad"]
    alpha_deg = PO["alpha_star_deg"]
    theta_lo_deg = PO["theta_lo_deg"]
    y_td = L0 * np.cos(alpha)

    i_td = int(np.argmax(ph == 1))
    i_lo = int(len(ph) - 1 - np.argmax(ph[::-1] == 1))
    st = slice(i_td, i_lo + 1)
    x_foot = x[i_td] + L0 * np.sin(alpha)

    fig = plt.figure(figsize=(11.0, 7.6))
    gs = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ---------------- (a) schematic ----------------
    ax_a.set_title("(a) SLIP single-stride schematic", fontsize=SUB_FS)
    ax_a.grid(False)
    ax_a.set_facecolor("#FBFCFD")
    for sp in ("left", "bottom"):
        ax_a.spines[sp].set_visible(False)
    ax_a.set_xticks([])
    ax_a.set_yticks([])

    x_hi, x_hf = -0.345, x[-1] + 0.345
    ax_a.add_patch(patches.Rectangle((x_hi, -0.10), x_hf - x_hi, 0.10,
                                     facecolor="#DDE3EA", edgecolor="none", zorder=0))
    ax_a.plot([x_hi, x_hf], [0, 0], color=C_SLATE, lw=1.5, zorder=1)
    for xh in np.linspace(x_hi, x_hf, 36):
        ax_a.plot([xh, xh - 0.030], [0, -0.047], color=C_GREY, lw=0.6, zorder=1)

    x_ax = x_hi + 0.022
    for dxy in ((0.195, 0.0), (0.0, 0.195)):
        ax_a.annotate("", xy=(x_ax + dxy[0], dxy[1]), xytext=(x_ax, 0.0),
                      arrowprops=dict(arrowstyle="-|>", color="#1A1A1A", lw=1.1,
                                      mutation_scale=9), zorder=12)
    ax_a.text(x_ax + 0.205, 0.004, r"$x$", fontsize=9.2, color="#1A1A1A",
              ha="left", va="bottom")
    ax_a.text(x_ax + 0.012, 0.200, r"$y$", fontsize=9.2, color="#1A1A1A",
              ha="left", va="bottom")

    f1, f2 = ph == 0, ph == 2
    ax_a.plot(x[f1], y[f1], color=C_DEEP, lw=2.1, ls=(0, (5, 2.2)), zorder=4,
              label="Flight phase (ballistic)")
    ax_a.plot(x[f2], y[f2], color=C_DEEP, lw=2.1, ls=(0, (5, 2.2)), zorder=4)
    ax_a.plot(x[st], y[st], color=C_TEAL, lw=2.8, zorder=5, label="Stance-phase CoM path")

    i_mid = i_td + int(np.argmin(leg[st]))
    ax_a.plot([x_foot, x[i_td]], [0.0, y[i_td]], color=C_AMBER, lw=1.4, zorder=6)
    ax_a.plot([x_foot, x[i_lo]], [0.0, y[i_lo]], color=C_SKY, lw=1.4,
              ls=(0, (3.5, 2)), zorder=6)
    sx, sy = spring_path((x_foot, 0.0), (x[i_mid], y[i_mid]), n_coils=7, width=0.028)
    ax_a.plot(sx, sy, color=C_SLATE, lw=1.7, solid_joinstyle="miter", zorder=7,
              label=r"Leg spring at max. compression $l_{\min}$")
    ax_a.plot([x_foot], [0.0], marker="o", ms=6.4, mfc=C_SLATE, mec="white", zorder=14)
    ax_a.text(x_foot - 0.022, -0.052, "Foot (CoP)", fontsize=ANN_FS, ha="right",
              va="top", color=C_SLATE)

    for idx in (0, i_td, i_mid, i_lo, len(x) - 1):
        ax_a.plot([x[idx]], [y[idx]], marker="o", ms=4.8, mfc="white",
                  mec=C_SLATE, mew=1.0, zorder=11)

    for xa in (x[0], x[-1]):
        ax_a.plot([xa, xa], [0.02, 0.655], color=C_CORAL, lw=1.2,
                  ls=(0, (1.6, 1.6)), zorder=3)
    ax_a.text(x[0] - 0.016, 0.238, r"$\Sigma_{\mathrm{apex}}$", fontsize=ANN_FS,
              color=C_CORAL, ha="right", va="center", fontweight=BOLD)
    ax_a.text(x[-1] - 0.015, 0.660,
              r"$\Sigma_{\mathrm{apex}}$: next apex" "\n" "(Poincaré section)",
              fontsize=ANN_FS, color=C_CORAL, ha="right", va="bottom",
              fontweight=BOLD)

    ax_a.plot([x_foot, x_foot], [0.0, 0.34], color=C_GREY_L, lw=0.9,
              ls=(0, (2, 2)), zorder=3)
    ax_a.add_patch(patches.Arc((x_foot, 0.0), 0.30, 0.30, angle=0.0,
                               theta1=90.0, theta2=90.0 + alpha_deg,
                               color=C_AMBER, lw=1.6, zorder=9))
    ax_a.text(x_foot - 0.075, 0.098,
              rf"Touchdown $\alpha_{{\mathrm{{td}}}}=\alpha^*={sig(alpha_deg)}^\circ$",
              fontsize=ANN_FS, color=C_AMBER, fontweight=BOLD, ha="right",
              va="center")
    ax_a.add_patch(patches.Arc((x_foot, 0.0), 0.30, 0.30, angle=0.0,
                               theta1=90.0 - abs(theta_lo_deg), theta2=90.0,
                               color=C_SKY, lw=1.6, zorder=9))
    ax_a.text(x_foot + 0.078, 0.098,
              rf"Lift-off $\theta_{{\mathrm{{lo}}}}={sig(theta_lo_deg)}^\circ$",
              fontsize=ANN_FS, color=C_SKY, fontweight=BOLD, ha="left",
              va="center")

    i_pk = i_td + int(np.argmax(Fz[st]))
    i_fx = i_td + int(np.argmax(Fx[st]))
    s_z = 0.285 / Fz.max()
    s_x = s_z * 2.4
    ax_a.annotate("", xy=(x_foot, Fz[i_pk] * s_z), xytext=(x_foot, 0.0),
                  arrowprops=dict(arrowstyle="-|>", color=C_CORAL, lw=2.4,
                                  mutation_scale=13), zorder=13)
    ax_a.annotate("", xy=(x_foot + Fx[i_fx] * s_x, 0.0), xytext=(x_foot, 0.0),
                  arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=2.4,
                                  mutation_scale=13), zorder=13)
    ax_a.text(x_foot + 0.030, Fz[i_pk] * s_z + 0.004,
              rf"$F_z^{{\max}}={sig(PO['Fz_max_N'])}$ N $={sig(PO['Fz_max_bw'])}$ BW",
              fontsize=ANN_FS, color=C_CORAL, fontweight=BOLD, va="bottom",
              ha="left", bbox=soft_box(), zorder=14)
    ax_a.text(x_foot + Fx[i_fx] * s_x + 0.018, 0.012,
              rf"$F_x^{{\max}}={sig(Fx[i_fx])}$ N", fontsize=ANN_FS, color=C_RED,
              fontweight=BOLD, va="bottom", ha="left", zorder=14)

    ax_a.annotate("Touchdown event\n" rf"$y_{{\mathrm{{td}}}}=l_0\cos\alpha^*={sig(y_td)}$ m",
                  xy=(x[i_td], y[i_td]), xytext=(x_hi + 0.015, 0.405),
                  fontsize=ANN_FS, color=C_SLATE, ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.85),
                  bbox=soft_box())
    ax_a.annotate("Lift-off event\n" r"$l=l_0$", xy=(x[i_lo], y[i_lo]),
                  xytext=(x_hf - 0.015, 0.405),
                  fontsize=ANN_FS, color=C_SLATE, ha="right", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.85),
                  bbox=soft_box())
    ax_a.annotate(rf"$l_{{\min}}={sig(PO['l_min_m'])}$ m",
                  xy=(x[i_mid], y[i_mid] + 0.004), xytext=(x[i_mid], 0.560),
                  fontsize=ANN_FS, color=C_TEAL, ha="center", va="bottom",
                  fontweight=BOLD,
                  arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85),
                  bbox=soft_box())
    ax_a.text(x[0] + 0.014, y[0] + 0.018, rf"$y_a^*={sig(YA_STAR)}$ m",
              fontsize=ANN_FS, color=C_DEEP, fontweight=BOLD, va="bottom", ha="left")
    ax_a.text(x[-1] - 0.012, y[-1] + 0.018, rf"$v_x^*={sig(VX_STAR)}$ m/s",
              fontsize=ANN_FS, color=C_DEEP, fontweight=BOLD, va="bottom", ha="right")

    ax_a.set_xlabel(rf"To scale; stride length ${sig(PO['step_length_m'])}$ m, "
                    rf"$T_{{\mathrm{{step}}}}={sig(PO['T_step_s']*1e3)}$ ms", fontsize=8.6)
    ax_a.set_xlim(x_hi, x_hf)
    ax_a.set_ylim(-0.10, 0.90)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.legend(loc="upper left", ncol=1, fontsize=7.2, bbox_to_anchor=(0.0, 1.005))

    # ---------------- (b) nominal orbit ----------------
    ax_b.set_title("(b) Nominal periodic orbit and leg-compression envelope",
                   fontsize=SUB_FS)
    ax_b.plot(x, y, color=C_DEEP, lw=2.0, label=r"CoM path $(x,\,y)$", zorder=5)
    ax_b.fill_between(x[st], y[st], y_td, color=C_TEAL, alpha=0.16, zorder=2,
                      label="Stance compression")
    ax_b.axhline(YA_STAR, color=C_GREY, lw=1.0, ls=(0, (4, 2.4)), zorder=3)
    ax_b.axhline(PO["y_min_m"], color=C_CORAL, lw=1.1, ls=(0, (4, 2.4)), zorder=3)
    ax_b.axhline(y_td, color=C_AMBER, lw=1.0, ls=(0, (1.8, 1.8)), zorder=3)

    ax_bt = twin(ax_b)
    ax_bt.plot(x[st], leg[st], color=C_SKY, lw=1.6, ls="-", zorder=4,
               label=r"Leg length $l(t)$ (right axis)")
    ax_bt.set_ylabel(r"Leg length $l$ (m)", color=C_SKY)
    ax_bt.tick_params(axis="y", colors=C_SKY)
    ax_bt.set_ylim(0.374, 0.577)

    ax_b.text(x[-1] + 0.01, YA_STAR + 0.004, rf"$y_a^*={sig(YA_STAR)}$ m",
              fontsize=ANN_FS, color=C_GREY, ha="right", va="bottom")
    ax_b.text(x[i_mid], 0.3455,
              rf"$y_{{\min}}={sig(PO['y_min_m'])}$ m "
              rf"(max. compression ${pct(PO['max_compression_ratio'])}$)",
              fontsize=ANN_FS, color=C_CORAL, ha="center", va="bottom",
              fontweight=BOLD)
    ax_b.text(0.008, y_td + 0.005,
              rf"$y_{{\mathrm{{td}}}}=l_0\cos\alpha^*={sig(y_td)}$ m",
              fontsize=ANN_FS, color=C_AMBER, ha="left", va="bottom")
    ax_b.set_xlabel(r"Horizontal position $x$ (m)")
    ax_b.set_ylabel(r"CoM height $y$ (m)")
    ax_b.set_xlim(-0.02, x[-1] + 0.02)
    ax_b.set_ylim(0.340, 0.725)
    merged_legend(ax_b, ax_bt, loc="upper center", ncol=3, fontsize=7.4,
                  bbox_to_anchor=(0.50, 1.012))

    # ---------------- (c) GRFs and friction ratio ----------------
    ax_c.set_title(r"(c) Stance ground reaction forces and friction ratio",
                   fontsize=SUB_FS)
    ts = t[st] - t[i_td]
    ax_c.plot(ts, Fz[st], color=C_DEEP, lw=2.0, label=r"Normal $F_z(t)$")
    ax_c.plot(ts, Fx[st], color=C_TEAL, lw=1.8, label=r"Tangential $F_x(t)$")
    ax_c.axhline(M * G, color=C_GREY_L, lw=1.0, ls=(0, (4, 2.4)))
    ax_c.text(0.055, M * G + 12, rf"$mg={sig(M*G)}$ N", fontsize=ANN_FS,
              color=C_GREY, ha="center", va="bottom")
    ax_c.axhline(0.0, color="#999999", lw=0.7)
    ax_c.set_xlabel(r"Stance time $t-t_{\mathrm{td}}$ (s)")
    ax_c.set_ylabel(r"Ground reaction force (N)")
    ax_c.set_xlim(0, ts[-1])
    ax_c.set_ylim(-190, 640)

    ax_ct = twin(ax_c)
    ax_ct.plot(ts, fr[st], color=C_CORAL, lw=2.1,
               label=r"$|F_x/F_z|$ (right axis)")
    i_mu = int(np.argmax(fr[st]))
    ax_ct.plot([ts[i_mu]], [fr[st][i_mu]], marker="*", ms=11, color=C_RED,
               mec="white", mew=0.7, zorder=8)
    ax_ct.axhline(PO["mu_req"], color=C_RED, lw=1.0, ls=(0, (2, 2)))
    ax_ct.set_ylabel(r"Friction ratio $|F_x(t)/F_z(t)|$", color=C_CORAL)
    ax_ct.tick_params(axis="y", colors=C_CORAL)
    ax_ct.set_ylim(0.0, 0.77)
    ax_ct.annotate(rf"Peak $\mu_{{\mathrm{{req}}}}={sig(PO['mu_req'])}=\tan\alpha^*$"
                   "\n(at both touchdown and lift-off)",
                   xy=(ts[i_mu], fr[st][i_mu]), xytext=(0.985, 0.790),
                   textcoords=ax_ct.transAxes, fontsize=ANN_FS, color=C_RED,
                   ha="right", va="center", fontweight=BOLD,
                   arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95),
                   bbox=soft_box())
    ax_ct.text(0.012, 0.030,
               rf"$T_{{\mathrm{{st}}}}={sig(PO['T_stance_s']*1e3)}$ ms, "
               rf"duty factor $={sig(PO['duty_factor'])}$",
               transform=ax_ct.transAxes, fontsize=ANN_FS, color=C_SLATE,
               va="bottom", ha="left", bbox=soft_box())
    merged_legend(ax_c, ax_ct, loc="upper center", ncol=3, fontsize=7.4,
                  bbox_to_anchor=(0.50, 1.010))

    # ---------------- (d) energy conservation ----------------
    ax_d.set_title(r"(d) Relative mechanical-energy error $|\Delta E(t)|/E^*$",
                   fontsize=SUB_FS)
    e_rk4 = np.abs(arr(tr["E_residual_rel"]))
    e_sci = np.abs(arr(trs["E_residual_rel"]))
    floor = 1e-17
    ax_d.semilogy(t, np.maximum(e_rk4, floor), color=C_DEEP, lw=1.7,
                  label=rf"RK4 (fixed $\Delta t={sig(PAR['dt_rk4'])}$ s)")
    ax_d.semilogy(arr(trs["t"]), np.maximum(e_sci, floor), color=C_CORAL, lw=1.7,
                  label="SciPy DOP853 (adaptive step)")
    ax_d.axhline(abs(PO["rel_energy_err_rk4"]), color=C_DEEP, lw=1.0, ls=(0, (3, 2)))
    ax_d.axhline(abs(PO["rel_energy_err_scipy"]), color=C_CORAL, lw=1.0, ls=(0, (3, 2)))
    ax_d.axvspan(t[i_td], t[i_lo], color=C_TEAL, alpha=0.10, zorder=0)
    ax_d.text(t[i_lo] - 0.004, 2.2e-10, "Stance", fontsize=ANN_FS,
              color=C_TEAL, ha="right", va="top", fontweight=BOLD)
    ax_d.set_xlabel(r"Time $t$ (s)")
    ax_d.set_ylabel(r"$|\Delta E(t)|/E^*$")
    ax_d.set_xlim(0, t[-1])
    ax_d.set_ylim(floor, 3e-10)
    log_ax(ax_d)
    ev_max = max(E1["rk4_vs_scipy_dop853"]["event_residuals_rk4"].values())
    txt = (rf"End of period: RK4 ${sig(abs(PO['rel_energy_err_rk4']))}$" "\n"
           rf"DOP853 ${sig(abs(PO['rel_energy_err_scipy']))}$" "\n"
           rf"$E^*={sig(PO['E_total_J'])}$ J; event residual $\leq{sig(ev_max)}$")
    ax_d.text(0.985, 0.045, txt, transform=ax_d.transAxes, fontsize=ANN_FS,
              ha="right", va="bottom", color=C_SLATE, bbox=soft_box())
    ax_d.legend(loc="upper left", fontsize=7.6)

    save(fig, "fig01_slip_schematic_and_orbit")


# ============================================================================
# Figure 2 - linearization accuracy / passive stability map / SLIP vs LIP
# ============================================================================
def fig02() -> None:
    pl = E2["poincare_linearization"]
    sd = E2["saltation_diagnostics"]
    tl = sd["theta_lo_sensitivity"]
    em = E2["energy_uncontrollable_mode"]
    pm = E2["passive_stability_phase_map"]
    red = E2["energy_manifold_1d_reduction"]

    fig = plt.figure(figsize=(13.2, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.04, 1.00, 0.94])
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))

    # ---------------- (a) linearization / saltation bars ----------------
    ax_a.set_title("(a) Linearization accuracy and saltation terms", fontsize=SUB_FS)
    labels = [
        "Full saltation $A_P$\nvs. finite difference",
        "Lift-off sensitivity\n(full $E_s$) vs. FD",
        "Lift-off correction\nomitted ($\\Phi$ only)",
        "Touchdown variation\n$S_{0z}[3,0]$ omitted",
        "Black-box 2D DARE\nresidual",
    ]
    vals = [
        pl["err_A_fro"],
        tl["err_exact_vs_fd"]["max"],
        tl["err_no_saltation_vs_fd"]["max"],
        sd["touchdown_event_variation"]["err_A_P_if_dropped"],
        em["dare_2d_attempt"].get("dare_residual"),
    ]
    cols = [C_TEAL, C_TEAL, C_AMBER, C_CORAL, C_RED]
    if vals[-1] is None:
        labels, vals, cols = labels[:-1], vals[:-1], cols[:-1]
    xs = np.arange(len(vals))
    bars = ax_a.bar(xs, vals, width=0.60, color=cols, edgecolor="white", linewidth=0.7,
                    zorder=3)
    ax_a.set_yscale("log")
    ax_a.set_ylim(2e-10, 1e5)
    log_ax(ax_a)
    ax_a.axhline(1.0, color=C_GREY, lw=1.0, ls=(0, (4, 2.4)), zorder=2)
    ax_a.text(-0.42, 1.30, r"$O(1)$ error", fontsize=ANN_FS, color=C_GREY,
              ha="left", va="bottom")
    notes = [rf"${sig(vals[0])}$", rf"${sig(vals[1])}$",
             rf"${sig(vals[2])}$" "\n" rf"(${pct(tl['err_no_saltation_vs_fd']['rel_max'])}$)",
             rf"${sig(vals[3])}$"] + ([rf"${sig(vals[4])}$"] if len(vals) > 4 else [])
    for b, v, s in zip(bars, vals, notes):
        inside = v > 1e-2
        ax_a.text(b.get_x() + b.get_width() / 2, v / 1.8 if inside else v * 1.55, s,
                  fontsize=6.9, ha="center", va="top" if inside else "bottom",
                  color="white" if inside else "#1A1A1A", zorder=5)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(labels, fontsize=6.6, rotation=32, ha="right",
                         rotation_mode="anchor")
    ax_a.set_ylabel("Absolute error / residual")
    eig = sorted(em["eigvals_sorted"])
    ax_a.text(0.015, 0.975,
              rf"Uncontrollable 2D mode: $\mathrm{{eig}}(A_P)=\{{{sig(eig[0])},\ {sig(eig[1])}\}}$"
              "\n"
              rf"$w_E B_P={sig(em['w_E_B_P'])}$, $\mathrm{{rank}}\,\mathcal{{C}}_{{\mathrm{{2D}}}}={em['ctrb_rank_2d']}$"
              "\n"
              + (rf"Black-box DARE: $\|P\|_F={sig(em['dare_2d_attempt']['P_frobenius_norm'])}$, "
               r"$\rho_{\mathrm{cl}}=1$"
               if isinstance(em['dare_2d_attempt'].get('P_frobenius_norm'), (int, float))
               else "Black-box DARE: solver raised (symplectic pencil eigenvalues near the unit circle)"),
              transform=ax_a.transAxes, fontsize=6.8, va="top", ha="left",
              color=C_SLATE, bbox=soft_box())

    # ---------------- (b) passive stability map ----------------
    ax_b.set_title(r"(b) Passive stability map $|a_P|$ over $(v_x^*,\,k)$", fontsize=SUB_FS)
    kv = arr(pm["k_vals_N_per_m"]) / 1000.0
    vv = arr(pm["vx_vals_m_s"])
    A = np.abs(arr(pm["abs_a_P"]))
    MU = arr(pm["mu_req_tan_alpha_star"])
    ax_b.grid(False)

    def edges(c):
        c = np.asarray(c, dtype=float)
        e = np.empty(c.size + 1)
        e[1:-1] = 0.5 * (c[:-1] + c[1:])
        e[0] = c[0] - (c[1] - c[0]) / 2
        e[-1] = c[-1] + (c[-1] - c[-2]) / 2
        return e

    cmap = LinearSegmentedColormap.from_list(
        "oceandusk", ["#14532D", C_TEAL, "#CFE8E3", C_GOLD, C_CORAL, "#7F1D1D"])
    mesh = ax_b.pcolormesh(edges(vv), edges(kv), A, cmap=cmap, shading="auto",
                           norm=LogNorm(vmin=max(A.min(), 0.3), vmax=A.max()),
                           rasterized=True)
    cb = fig.colorbar(mesh, ax=ax_b, pad=0.015, aspect=22)
    cb.set_label(r"$|a_P|$ (log scale)", fontsize=8.6)
    cb.ax.tick_params(labelsize=7.6)

    VX, KK = np.meshgrid(vv, kv)
    cs1 = ax_b.contour(VX, KK, A, levels=[1.0], colors="white", linewidths=2.1)
    ax_b.clabel(cs1, fmt={1.0: r"$|a_P|=1$"}, fontsize=7.6, inline=True)
    cs2 = ax_b.contour(VX, KK, MU, levels=[0.35, 0.50, 0.70],
                       colors="#1A1A1A", linewidths=0.85, linestyles="dashed")
    ax_b.clabel(cs2, fmt=lambda v: rf"$\mu_{{\mathrm{{req}}}}={v:.2f}$", fontsize=6.9,
                inline=True)
    ax_b.plot([VX_STAR], [K_NOM / 1000.0], marker="*", ms=16,
              mfc=C_GOLD, mec="#1A1A1A", mew=0.9, zorder=9)
    ax_b.annotate("Nominal operating point\n"
                  rf"$|a_P|={sig(abs(red['a_P']))}>1$ (passively unstable)",
                  xy=(VX_STAR, K_NOM / 1000.0),
                  xytext=(2.15, 7.85), fontsize=ANN_FS, color="#1A1A1A",
                  fontweight=BOLD, ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color="#1A1A1A", lw=0.95),
                  bbox=soft_box(alpha=0.94))
    sm = pm["mu_req_stats"]
    ax_b.set_xlabel(r"Nominal horizontal speed $v_x^*$ (m/s)" "\n"
                    rf"Stable cells {pm['n_passively_stable']}/{pm['n_total']}: "
                    rf"mean $\mu_{{\mathrm{{req}}}}={sig(sm['stable_cells_mu_mean'])}$ "
                    rf"vs. ${sig(sm['unstable_cells_mu_mean'])}$ (unstable)",
                    fontsize=8.6)
    ax_b.set_ylabel(r"Leg stiffness $k$ (kN/m)")

    # ---------------- (c) a_P(k) vs cosh ----------------
    ax_c.set_title(r"(c) Exact SLIP $a_P(k)$ vs. SLIP-LIP $\cosh(\omega T_{\mathrm{st}})$",
                   fontsize=SUB_FS)
    sw = red["stiffness_sweep_a_P_vs_cosh"]
    ks = arr([r["k"] for r in sw]) / 1000.0
    aP = arr([r["a_P"] for r in sw])
    ch = arr([r["cosh_w_Tstance"] for r in sw])
    rel = arr([r["rel_diff_a_P_vs_cosh"] for r in sw])
    ax_c.plot(ks, aP, "-o", color=C_DEEP, lw=1.9, ms=5.2, mfc="white", mew=1.3,
              label=r"Exact SLIP reduction $a_P(k)$")
    ax_c.plot(ks, ch, "-s", color=C_SKY_L, lw=1.7, ms=4.8, mfc="white", mew=1.2,
              label=r"SLIP-LIP $\cosh(\omega T_{\mathrm{st}})$")
    ax_c.fill_between(ks, ch, aP, color=C_CORAL, alpha=0.16, label="Model mismatch")
    ax_c.axhline(1.0, color=C_GREY, lw=1.1, ls=(0, (4, 2.4)))
    ax_c.text(ks[-1], 0.96, r"$|a_P|=1$", fontsize=ANN_FS, color=C_GREY,
              ha="right", va="top")
    ax_c.set_xlabel(r"Leg stiffness $k$ (kN/m)")
    ax_c.set_ylabel(r"Reduced eigenvalue $a_P$")
    ax_c.set_ylim(0.38, 3.75)

    ax_ct = twin(ax_c)
    ax_ct.plot(ks, rel * 100, "-^", color=C_AMBER, lw=1.4, ms=4.4, mfc="white",
               mew=1.0, label="Relative deviation (right axis)")
    ax_ct.set_ylabel("Relative deviation (%)", color=C_AMBER)
    ax_ct.tick_params(axis="y", colors=C_AMBER)
    ax_ct.set_ylim(-26, 96)
    i_nom = int(np.argmin(np.abs(ks - K_NOM / 1000.0)))
    ax_c.annotate(rf"$k^*={sig(ks[i_nom])}$ kN/m:" "\n"
                  rf"$a_P={sig(aP[i_nom])}$ vs. $\cosh={sig(ch[i_nom])}$" "\n"
                  rf"(deviation ${pct(rel[i_nom])}$)",
                  xy=(ks[i_nom], aP[i_nom]), xytext=(0.52, 0.80),
                  textcoords=ax_c.transAxes,
                  fontsize=ANN_FS, color=C_SLATE, fontweight=BOLD, ha="left",
                  arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.9),
                  bbox=soft_box(), va="center")
    merged_legend(ax_c, ax_ct, loc="lower left", fontsize=7.0,
                  bbox_to_anchor=(0.0, 0.0))

    save(fig, "fig02_linearization_and_passive_stability")


# ============================================================================
# Figure 3 - DARE solvers / three-track verification / shooting / convergence
# ============================================================================
def fig03() -> None:
    d2 = E3["dare_2d_slip_lip"]
    dt_key = [k for k in E3 if k.startswith("dual_track_finite_horizon")][0]
    N_dt = int(re.search(r"N(\d+)", dt_key).group(1))
    dt = E3[dt_key]["PN_eq_P_DARE"]
    tracks = dt["tracks"]
    col = E3["symplectic_shooting_collapse"]
    fh = E3["finite_horizon_convergence"]

    fig = plt.figure(figsize=(11.6, 8.0))
    gs = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ---------------- (a) DARE solver convergence ----------------
    ax_a.set_title("(a) DARE convergence: value iteration vs. Kleinman-Newton",
                   fontsize=SUB_FS)
    vi = d2["solvers"]["value_iteration_handwritten"]
    kn = d2["solvers"]["kleinman_newton_handwritten"]
    rv = np.maximum(arr(vi["res_history"]), 1e-16)
    rk = np.maximum(arr(kn["res_history"]), 1e-16)
    ax_a.semilogy(np.arange(1, rv.size + 1), rv, "-o", color=C_SKY, lw=1.6, ms=3.4,
                  mfc="white", mew=0.8,
                  label=rf"Value iteration ({vi['n_iter']} iter., linear)")
    ax_a.semilogy(np.arange(1, rk.size + 1), rk, "-D", color=C_CORAL, lw=2.1, ms=5.4,
                  mfc="white", mew=1.3,
                  label=rf"Kleinman-Newton ({kn['n_iter']} iter., quadratic)")
    ax_a.axhline(1e-15, color=C_GREY, lw=1.0, ls=(0, (4, 2.4)))
    ax_a.text(vi["n_iter"], 1.5e-15, r"$10^{-15}$ machine-precision floor",
              fontsize=ANN_FS, color=C_GREY, ha="right", va="bottom")
    ax_a.set_xlabel("Iteration")
    ax_a.set_ylabel(r"Riccati residual $\|P_{j+1}-P_j\|_F$")
    ax_a.set_xlim(0, vi["n_iter"] + 2)
    ax_a.set_ylim(2e-16, 3e2)
    log_ax(ax_a)
    ax_a.text(0.985, 0.960,
              rf"SciPy DARE cross-check: $\max|\Delta P|={sig(d2['max_pairwise_P_diff'])}$"
              "\n"
              rf"$\rho(A_d-B_dK^*)={sig(d2['rho_closed_loop'])}$",
              transform=ax_a.transAxes, fontsize=ANN_FS, ha="right", va="top",
              color=C_SLATE, bbox=soft_box())
    ax_a.legend(loc="lower left", fontsize=7.6, bbox_to_anchor=(0.015, 0.02))

    # ---------------- (b) three-track verification ----------------
    ax_b.set_title(rf"(b) Three-track verification of the optimal policy ($N={N_dt}$)",
                   fontsize=SUB_FS)
    U_dp = arr(tracks["dp_riccati"]["U"]).ravel()
    U_ms = arr(tracks["pmp_multiple_shooting"]["U"]).ravel()
    U_qp = arr(tracks["direct_qp_kkt"]["U"]).ravel()
    Lam = arr(tracks["dp_riccati"]["Lam"])
    Nu = arr(tracks["direct_qp_kkt"]["Nu"])
    ks = np.arange(U_dp.size)

    ax_b.plot(ks, U_dp, "-o", color=C_DEEP, lw=2.3, ms=6.2, mfc="white", mew=1.4,
              label=r"DP Riccati $u_k$", zorder=5)
    ax_b.plot(ks, U_ms, ls="none", marker="s", ms=4.6, color=C_TEAL, mfc="none",
              mew=1.4, label=r"Indirect PMP (multiple shooting) $u_k$", zorder=6)
    ax_b.plot(ks, U_qp, ls="none", marker="x", ms=5.2, color=C_CORAL, mew=1.5,
              label=r"Direct QP-KKT $u_k$", zorder=7)
    ax_b.set_xlabel(r"Stage index $k$")
    ax_b.set_ylabel(r"Optimal control $u_k$ (m)")
    ax_b.set_xlim(-0.6, U_dp.size - 0.4)

    ax_bt = twin(ax_b)
    ax_bt.plot(np.arange(Lam.shape[0]), Lam[:, 0], "-", color=C_SKY_L, lw=1.4,
               alpha=0.9, label=r"DP costate $\lambda_{k}^{(1)}$ (right axis)")
    ax_bt.plot(np.arange(1, Nu.shape[0] + 1), Nu[:, 0], ls="none", marker="^", ms=4.0,
               color=C_AMBER, mfc="none", mew=1.2,
               label=r"QP multiplier $\nu_{k-1}^{(1)}$ (right axis)")
    ax_bt.set_ylabel(r"Costate / multiplier $\lambda_{k+1}=\nu_k$", color=C_SKY)
    ax_bt.tick_params(axis="y", colors=C_SKY)

    errs = [
        ("PMP multiple shooting", tracks["pmp_multiple_shooting"]["err_U_vs_dp"]),
        ("Direct QP-KKT", tracks["direct_qp_kkt"]["err_U_vs_dp"]),
        (r"Multiplier gap $|\lambda_{k+1}-\nu_k|$", tracks["direct_qp_kkt"][
            "multiplier_consistency_max_abs_Lam_kp1_minus_Nu_k"]),
    ]
    lines = "\n".join(rf"{k}: ${sig(v)}$" for k, v in errs)
    ax_b.text(0.985, 0.50,
              "Max. deviation from DP baseline\n" + lines + "\n"
              rf"Common optimal cost $J^*={sig(dt['J_all_tracks']['dp_riccati'])}$",
              transform=ax_b.transAxes, fontsize=6.9, ha="right", va="center",
              color=C_SLATE, bbox=soft_box())
    merged_legend(ax_b, ax_bt, loc="upper right", fontsize=7.0, ncol=1)

    # ---------------- (c) shooting breakdown ----------------
    ax_c.set_title(r"(c) Shooting-method conditioning vs. horizon length",
                   fontsize=SUB_FS)
    rows = col["rows"]
    Ns = arr([r["N"] for r in rows])
    ss = [r["single_shooting"] for r in rows]
    ms_ = [r["multiple_shooting"] for r in rows]
    fl = 1e-18
    series = [
        (arr([s["err_U"] for s in ss]), C_RED, "-o", 2.2, r"Single shooting $\mathrm{err}_U$"),
        (arr([s["accuracy_estimate_eps_times_growth"] for s in ss]), C_CORAL,
         (0, (4, 2)), 1.6, r"$\varepsilon_{\mathrm{mach}}\cdot\mathrm{growth}$ (bound)"),
        (arr([s["cond_Phi"] for s in ss]), C_AMBER, "-s", 1.5,
         r"$\mathrm{cond}(\Phi)=\mathrm{cond}(T^N)$"),
        (arr([s["cond_M"] for s in ss]), C_SKY, "-^", 1.5,
         r"Single shooting $\mathrm{cond}(M)$"),
        (arr([m["cond_sys"] for m in ms_]), C_GREY, "-v", 1.3,
         r"Multiple shooting $\mathrm{cond}(\mathrm{sys})$"),
        (arr([m["err_U"] for m in ms_]), C_TEAL, "-D", 2.2,
         r"Multiple shooting $\mathrm{err}_U$"),
    ]
    for v, c, style, lw, lab in series:
        v = np.maximum(v, fl)
        if isinstance(style, str):
            ax_c.semilogy(Ns, v, style, color=c, lw=lw, ms=4.2, mfc="white", mew=1.0,
                          label=lab)
        else:
            ax_c.semilogy(Ns, v, ls=style, color=c, lw=lw, label=lab)
    ax_c.axhline(1.0, color="#999999", lw=0.8, ls=(0, (1.6, 1.6)))
    ax_c.set_xlabel(r"Horizon length $N$")
    ax_c.set_ylabel("Magnitude")
    ax_c.set_xlim(Ns[0] - 1.5, Ns[-1] + 1.5)
    ax_c.set_ylim(1e-30, 1e36)
    ax_c.set_yticks([1e-24, 1e-18, 1e-12, 1e-6, 1e0, 1e6, 1e12, 1e18, 1e24, 1e30])
    ax_c.set_xticks(Ns)
    cmr = col["cond_M_range"]
    ax_c.text(0.015, 0.970,
              rf"$\rho(A_{{\mathrm{{cl}}}})={sig(col['rho_closed_loop_measured'])}$;  "
              rf"$\mathrm{{cond}}(M)\in[{sig(cmr[0])},\ {sig(cmr[1])}]$ (bounded)"
              "\n"
              rf"$\mathrm{{err}}_U$: single $\to{sig(max(s['err_U'] for s in ss))}$,  "
              rf"multiple $\leq{sig(max(m['err_U'] for m in ms_))}$",
              transform=ax_c.transAxes, fontsize=6.9, ha="left", va="top",
              color=C_SLATE, bbox=soft_box())
    ax_c.legend(loc="lower center", fontsize=6.6, ncol=2,
                bbox_to_anchor=(0.50, 0.005))

    # ---------------- (d) finite-horizon convergence ----------------
    ax_d.set_title(r"(d) Finite-horizon Riccati convergence to the DARE solution",
                   fontsize=SUB_FS)
    Nf = arr([r["N"] for r in fh["rows"]])
    pq = np.maximum(arr([r["PN_eq_Q"]["norm_P0_minus_P_DARE"] for r in fh["rows"]]), 1e-18)
    pd = np.maximum(arr([r["PN_eq_P_DARE"]["norm_P0_minus_P_DARE"]
                         for r in fh["rows"]]), 1e-18)
    kq = np.maximum(arr([r["PN_eq_Q"]["norm_K0_minus_K_DARE"] for r in fh["rows"]]), 1e-18)
    ax_d.semilogy(Nf, pq, "-o", color=C_DEEP, lw=2.0, ms=5.4, mfc="white", mew=1.3,
                  label=r"$P_N=Q$: $\|P_0(N)-P_{\mathrm{DARE}}\|_F$")
    ax_d.semilogy(Nf, kq, "-^", color=C_SKY_L, lw=1.5, ms=4.6, mfc="white", mew=1.1,
                  label=r"$P_N=Q$: $\|K_0(N)-K_{\mathrm{DARE}}\|_F$")
    ax_d.semilogy(Nf, pd, "-D", color=C_CORAL, lw=1.9, ms=5.0, mfc="white", mew=1.2,
                  label=r"$P_N=P_{\mathrm{DARE}}$: fixed point")
    rho = d2["rho_closed_loop"]
    ref = pq[0] * rho ** (2 * (Nf - Nf[0]))
    ax_d.semilogy(Nf, np.maximum(ref, 1e-18), ls=(0, (3, 2)), color=C_GREY, lw=1.3,
                  label=rf"Envelope $\propto\rho(A_{{\mathrm{{cl}}}})^{{2N}}$, $\rho={sig(rho)}$")
    ax_d.axhline(1e-10, color=C_AMBER, lw=1.0, ls=(0, (1.8, 1.8)))
    ax_d.text(Nf[0], 1.5e-10, r"$10^{-10}$", fontsize=ANN_FS, color=C_AMBER,
              ha="left", va="bottom")
    ax_d.set_xlabel(r"Horizon length $N$")
    ax_d.set_ylabel("Deviation from infinite-horizon solution")
    ax_d.set_xlim(0, Nf[-1] + 2)
    ax_d.set_ylim(1e-18, 3e2)
    ax_d.set_xticks(Nf)
    log_ax(ax_d)
    i20 = int(np.argmin(np.abs(Nf - 20)))
    ax_d.annotate(rf"$N={int(Nf[i20])}$: ${sig(pq[i20])}$",
                  xy=(Nf[i20], pq[i20]), xytext=(0.30, 0.30),
                  textcoords=ax_d.transAxes,
                  fontsize=ANN_FS, color=C_DEEP, fontweight=BOLD, ha="left",
                  arrowprops=dict(arrowstyle="->", color=C_DEEP, lw=0.9),
                  bbox=soft_box(), va="center")
    ax_d.legend(loc="upper right", fontsize=7.0)

    save(fig, "fig03_dual_track_and_riccati_convergence")


# ============================================================================
# Figure 4 - extreme weight degeneration: gain and closed-loop pole limits
# ============================================================================
def _op_point(name: str):
    k = re.search(r"k=([\d.]+)", name)
    v = re.search(r"vx\*=([\d.]+)", name)
    return float(k.group(1)) / 1000.0, float(v.group(1))


def fig04() -> None:
    ex = E3["extreme_weight_degeneracy"]
    uns, stb = ex["unstable_1d_slip"], ex["stable_passive_slip"]
    ku, vu = _op_point(uns["name"])
    ks_, vs_ = _op_point(stb["name"])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.0, 4.6))

    cfg = [
        (uns, C_CORAL, "-o",
         rf"Open-loop unstable, $a_P={sig(uns['a'])}$" "\n" rf"($k={sig(ku)}$ kN/m, $v_x^*={sig(vu)}$ m/s)"),
        (stb, C_SKY, "-s",
         rf"Open-loop stable, $a_P={sig(stb['a'])}$" "\n" rf"($k={sig(ks_)}$ kN/m, $v_x^*={sig(vs_)}$ m/s)"),
    ]

    # ---------------- (a) |K*| vs r/q ----------------
    ax_a.set_title(r"(a) Optimal gain $|K^*|$ vs. weight ratio $r/q$", fontsize=SUB_FS)
    for node, c, mk, lab in cfg:
        rq = arr([r["r_over_q"] for r in node["rows"]])
        K = np.abs(arr([r["K"] for r in node["rows"]]))
        ax_a.loglog(rq, np.maximum(K, 1e-9), mk, color=c, lw=1.9, ms=3.6,
                    mfc="white", mew=0.85, label=lab)
    for node, c, _, _ in cfg:
        dead = abs(node["limit_r_over_q_to_zero"]["K_theory_a_over_b"])
        ax_a.axhline(dead, color=c, lw=1.0, ls=(0, (4, 2.4)), alpha=0.75)
    K_inf = abs(uns["limit_r_over_q_to_inf"]["K_theory"])
    ax_a.axhline(K_inf, color=C_RED, lw=1.1, ls=(0, (1.8, 1.8)))
    ax_a.set_xlabel(r"Weight ratio $r/q$")
    ax_a.set_ylabel(r"$|K^*|$ (rad per m/s)")
    ax_a.set_ylim(1e-7, 3.0)
    log_ax(ax_a, "y")
    log_ax(ax_a, "x")
    du = abs(uns["limit_r_over_q_to_zero"]["K_theory_a_over_b"])
    ds = abs(stb["limit_r_over_q_to_zero"]["K_theory_a_over_b"])
    ax_a.text(0.02, 0.975,
              rf"Deadbeat limit $|a/b|$: ${sig(du)}$ / ${sig(ds)}$",
              transform=ax_a.transAxes,
              fontsize=ANN_FS, color=C_SLATE, ha="left", va="top",
              fontweight=BOLD, bbox=soft_box())
    ax_a.annotate(r"Expensive-control limit ($r/q\to\infty$):" "\n"
                  rf"$|(a^2-1)/(ab)|={sig(K_inf)}\neq0$ (unstable mode)",
                  xy=(6e4, K_inf), xytext=(0.04, 0.55), textcoords=ax_a.transAxes,
                  fontsize=ANN_FS, color=C_RED,
                  fontweight=BOLD, ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
                  bbox=soft_box())
    ax_a.annotate(r"$|K^*|\to0$ (no actuation needed)" "\n"
                  rf"measured ${sig(abs(stb['limit_r_over_q_to_inf']['K_numeric']))}$",
                  xy=(1e6, abs(stb["limit_r_over_q_to_inf"]["K_numeric"])),
                  xytext=(0.55, 0.30), textcoords=ax_a.transAxes,
                  fontsize=ANN_FS, color=C_SKY,
                  fontweight=BOLD, ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_SKY, lw=1.0),
                  bbox=soft_box())
    ax_a.legend(loc="lower left", fontsize=6.9, bbox_to_anchor=(0.0, 0.015))

    # ---------------- (b) lam_cl vs r/q ----------------
    ax_b.set_title(r"(b) Closed-loop pole $\lambda_{\mathrm{cl}}^*$ vs. weight ratio $r/q$",
                   fontsize=SUB_FS)
    for node, c, mk, lab in cfg:
        rq = arr([r["r_over_q"] for r in node["rows"]])
        lam = arr([r["lam_cl"] for r in node["rows"]])
        ax_b.semilogx(rq, lam, mk, color=c, lw=1.9, ms=3.6, mfc="white", mew=0.85,
                      label=lab)
    lam_mirror = uns["limit_r_over_q_to_inf"]["lam_cl_theory"]
    ax_b.axhline(lam_mirror, color=C_RED, lw=1.2, ls=(0, (4, 2.4)))
    ax_b.text(1.3e-6, lam_mirror + 0.013,
              rf"Mirror pole $1/a_P={sig(lam_mirror)}$ "
              rf"(measured ${sig(uns['limit_r_over_q_to_inf']['lam_cl_numeric'])}$)",
              fontsize=ANN_FS, color=C_RED, ha="left", va="bottom", fontweight=BOLD)
    lam_ol = stb["limit_r_over_q_to_inf"]["lam_cl_theory"]
    ax_b.axhline(lam_ol, color=C_SKY, lw=1.2, ls=(0, (1.8, 1.8)))
    ax_b.text(1.3e-6, lam_ol + 0.013,
              rf"Open-loop pole $a_P={sig(lam_ol)}$ "
              rf"(measured ${sig(stb['limit_r_over_q_to_inf']['lam_cl_numeric'])}$)",
              fontsize=ANN_FS, color=C_SKY, ha="left", va="bottom", fontweight=BOLD)
    ax_b.axhline(1.0, color=C_GREY, lw=1.0, ls=(0, (3, 2)))
    ax_b.text(1e6, 1.012, r"Unit circle $|\lambda|=1$", fontsize=ANN_FS, color=C_GREY,
              ha="right", va="bottom")
    ax_b.annotate(r"Deadbeat $\lambda_{\mathrm{cl}}^*\to0$",
                  xy=(1e-5, 0.0), xytext=(3e-4, 0.17), fontsize=ANN_FS,
                  color=C_SLATE, fontweight=BOLD, ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=1.0),
                  bbox=soft_box())
    ax_b.set_xlabel(r"Weight ratio $r/q$")
    ax_b.set_ylabel(r"Closed-loop pole $\lambda_{\mathrm{cl}}^*$")
    ax_b.set_ylim(-0.045, 1.10)
    log_ax(ax_b, "x")
    ax_b.legend(loc="center left", fontsize=6.9, bbox_to_anchor=(0.0, 0.40))

    save(fig, "fig04_extreme_parameter_degeneration")


# ============================================================================
# Figure 5 - sampling time / controllability Gramian / optimality-realizability
# ============================================================================
def fig05() -> None:
    gu = E4["gramian_U_shape"]
    rows = E4["rows"]
    sweep = E4["real_nonlinear_slip_gait_period_sweep"]["rows"]

    Ts_main = arr([r["Ts"] for r in rows])
    cond_main = arr([r["gramian_N6"]["cond_number"] for r in rows])
    lmin_main = arr([r["gramian_N6"]["lambda_min"] for r in rows])
    sup = gu["supplementary_small_Ts"]
    Ts_sup = arr([s["Ts"] for s in sup])
    cond_sup = arr([s["cond_number"] for s in sup])
    lmin_sup = arr([s["lambda_min"] for s in sup])

    Ts_all = np.concatenate([Ts_sup, Ts_main])
    cond_all = np.concatenate([cond_sup, cond_main])
    lmin_all = np.concatenate([lmin_sup, lmin_main])
    o = np.argsort(Ts_all)
    Ts_all, cond_all, lmin_all = Ts_all[o], cond_all[o], lmin_all[o]
    _, uq = np.unique(np.round(Ts_all, 12), return_index=True)
    Ts_all, cond_all, lmin_all = Ts_all[uq], cond_all[uq], lmin_all[uq]

    fig = plt.figure(figsize=(11.6, 8.0))
    gs = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ---------------- (a) U-shaped Gramian condition number ----------------
    ax_a.set_title(r"(a) Controllability-Gramian condition number $\kappa(W_6(T_s))$",
                   fontsize=SUB_FS)
    Ts_opt = gu["N6_cond_min_at_Ts"]
    ax_a.axvspan(Ts_all[0], Ts_opt, color=C_SKY_L, alpha=0.10, zorder=0)
    ax_a.axvspan(Ts_opt, Ts_all[-1], color=C_CORAL, alpha=0.08, zorder=0)
    ax_a.loglog(Ts_all, cond_all, "-o", color=C_DEEP, lw=2.1, ms=3.8, mfc="white",
                mew=0.85, label=r"$\kappa(W_6(T_s))$", zorder=5)
    ax_a.plot([Ts_opt], [gu["N6_cond_min"]], marker="*", ms=16, mfc=C_GOLD,
              mec="#1A1A1A", mew=0.9, zorder=9)
    ax_a.annotate(rf"Minimum at $T_s={sig(Ts_opt)}$ s," "\n"
                  rf"$\kappa_{{\min}}={sig(gu['N6_cond_min'])}$",
                  xy=(Ts_opt, gu["N6_cond_min"]), xytext=(0.010, 2.0e7),
                  fontsize=ANN_FS, color="#1A1A1A", fontweight=BOLD, ha="center",
                  va="center",
                  arrowprops=dict(arrowstyle="->", color="#1A1A1A", lw=1.0),
                  bbox=soft_box(alpha=0.96))
    ax_a.text(0.0014, 2.0e10, r"Left branch: $T_s\to0$" "\n"
              r"$\lambda_{\min}\sim O(T_s^6)$ collapse",
              fontsize=ANN_FS, color=C_SKY, ha="left", va="top", fontweight=BOLD)
    ax_a.text(0.21, 2.0e10, r"Right branch: large $T_s$" "\n"
              r"$\cosh(\omega T_s)$ growth",
              fontsize=ANN_FS, color=C_CORAL, ha="right", va="top", fontweight=BOLD)
    ax_a.set_xlabel(r"Sampling period $T_s$ (s)")
    ax_a.set_ylabel(r"Condition number $\kappa(W_6)$")
    ax_a.set_ylim(1e2, 1e15)
    log_ax(ax_a, "x")
    log_ax(ax_a, "y")

    ax_at = twin(ax_a)
    ax_at.loglog(Ts_all, lmin_all, "-^", color=C_TEAL, lw=1.5, ms=3.4, mfc="white",
                 mew=0.8, label=r"$\lambda_{\min}(W_6)$ (right axis)")
    ax_at.set_ylabel(r"$\lambda_{\min}(W_6)$", color=C_TEAL)
    ax_at.tick_params(axis="y", colors=C_TEAL)
    ax_at.set_ylim(1e-9, 1e11)
    merged_legend(ax_a, ax_at, loc="upper left", fontsize=7.4,
                  bbox_to_anchor=(0.0, 1.005))
    ax_a.text(0.985, 0.985,
              rf"Amplification vs. minimum:" "\n"
              rf"${sig(cond_all[0]/gu['N6_cond_min'])}\times$ at $T_s={sig(Ts_all[0]*1e3)}$ ms" "\n"
              rf"${sig(gu['N6_cond_amplification_right'])}\times$ at $T_s={sig(Ts_all[-1])}$ s",
              transform=ax_a.transAxes, fontsize=6.9, ha="right", va="top",
              color=C_SLATE, bbox=soft_box())

    # ---------------- (b) ||K(Ts)|| and closed-loop spectral radius ----------------
    ax_b.set_title(r"(b) Optimal gain $\|K(T_s)\|$ and spectral radius $\rho(A_d-B_dK)$",
                   fontsize=SUB_FS)
    nk = arr([r["fixed_per_step_weights"]["norm_K"] for r in rows])
    rho = arr([r["fixed_per_step_weights"]["rho_closed_loop"] for r in rows])
    ax_b.plot(Ts_main, nk, "-o", color=C_DEEP, lw=2.0, ms=4.2, mfc="white",
                  mew=0.9, label=r"$\|K(T_s)\|$ (fixed per-step weights)")
    nk_c = arr([r["continuous_equivalent_scaling"]["norm_K"] for r in rows])
    ax_b.plot(Ts_main, nk_c, ls=(0, (4, 2)), color=C_SKY_L, lw=1.5,
                  label=r"$\|K(T_s)\|$ (continuous-equivalent $Q_d=Q_cT_s$)")
    ax_b.set_xlabel(r"Sampling period $T_s$ (s)")
    ax_b.set_ylabel(r"$\|K(T_s)\|$")
    ax_b.set_xlim(0, 0.465)
    ax_b.set_ylim(0.0, 1.10 * max(nk.max(), nk_c.max()))

    ax_bt = twin(ax_b)
    ax_bt.plot(Ts_main, rho, "-s", color=C_CORAL, lw=2.0, ms=4.2, mfc="white",
               mew=0.9, label=r"$\rho(A_d-B_dK)$ (right axis)")
    ax_bt.axhline(1.0, color=C_RED, lw=1.0, ls=(0, (2, 2)))
    ax_bt.set_ylabel(r"Closed-loop spectral radius $\rho$", color=C_CORAL)
    ax_bt.tick_params(axis="y", colors=C_CORAL)
    ax_bt.set_ylim(0.0, 1.10)
    ax_bt.text(0.46, 1.012, r"$\rho=1$ stability limit", fontsize=ANN_FS, color=C_RED,
               ha="right", va="bottom")
    ax_bt.annotate(r"$T_s\to0$: $\rho\to1$" "\n(vanishing per-step authority)",
                   xy=(Ts_main[0], rho[0]), xytext=(0.13, 0.93),
                   fontsize=ANN_FS, color=C_CORAL, fontweight=BOLD, va="center",
                   arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.95),
                   bbox=soft_box())
    ax_bt.annotate(rf"$T_s={sig(Ts_main[-1])}$ s: $\rho={sig(rho[-1])}$," "\n"
                   rf"$\|K\|={sig(nk[-1])}$",
                   xy=(Ts_main[-1], rho[-1]), xytext=(0.34, 0.78),
                   fontsize=ANN_FS, color=C_SLATE, fontweight=BOLD, va="center",
                   ha="center",
                   arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.95),
                   bbox=soft_box())
    merged_legend(ax_b, ax_bt, loc="lower left", fontsize=7.0,
                  bbox_to_anchor=(0.0, 0.02))

    # ---------------- (c) optimality vs realizability ----------------
    ax_c.set_title(r"(c) Optimal cost $J^*_{\mathrm{cont}}(T_s)$ vs. foot-placement offset $|u_0|$",
                   fontsize=SUB_FS)
    J = arr([r["continuous_equivalent_scaling"]["J_cont_equiv"] for r in rows])
    u0 = np.abs(arr([r["continuous_equivalent_scaling"]["u0_peak_m"] for r in rows]))
    ok = np.asarray([r["continuous_equivalent_scaling"]["u0_within_leg_reach"]
                     for r in rows], dtype=bool)
    ax_c.plot(Ts_main, J, "-o", color=C_DEEP, lw=2.1, ms=4.4, mfc="white", mew=0.9,
              label=r"$J^*_{\mathrm{cont}}(T_s)$ continuous-equivalent cost")
    ax_c.set_xlabel(r"Sampling period $T_s$ (s)")
    ax_c.set_ylabel(r"$J^*_{\mathrm{cont}}$")
    ax_c.set_xlim(0, 0.465)
    ax_c.set_ylim(0.0, 0.36)

    ax_ctw = twin(ax_c)
    ax_ctw.plot(Ts_main, u0, "-s", color=C_CORAL, lw=2.0, ms=4.2, mfc="white",
                mew=0.9, label=r"$|u_0(T_s)|$ first foot offset (right axis)")
    ax_ctw.axhline(L0, color=C_RED, lw=1.4, ls="-")
    ax_ctw.axhspan(L0, 1.2, color=C_RED, alpha=0.11, zorder=0)
    ax_ctw.plot(Ts_main[~ok], u0[~ok], ls="none", marker="x", ms=6.0, color=C_RED,
                mew=1.5, zorder=8, label="Infeasible (exceeds leg length)")
    ax_ctw.set_ylabel(r"$|u_0|$ (m)", color=C_CORAL)
    ax_ctw.tick_params(axis="y", colors=C_CORAL)
    ax_ctw.set_ylim(0.0, 1.05)
    ax_ctw.text(0.455, 0.985,
                rf"Leg-length limit $l_0={sig(L0)}$ m "
                rf"(infeasible above: {int((~ok).sum())}/{len(rows)})",
                fontsize=ANN_FS, color=C_RED, ha="right", va="center",
                fontweight=BOLD)
    i_hi = int(np.argmax(J))
    ax_c.text(0.035, 0.235,
              rf"$J^*({sig(Ts_main[i_hi], 2)}\,\mathrm{{s}})={sig(J[i_hi])}"
              rf"={sig(J[i_hi]/J[0])}\times J^*({sig(Ts_main[0], 1)}\,\mathrm{{s}})$",
              fontsize=ANN_FS, color=C_DEEP, fontweight=BOLD, ha="left",
              va="bottom")
    merged_legend(ax_c, ax_ctw, loc="upper left", fontsize=7.0,
                  bbox_to_anchor=(0.0, 0.90))

    # ---------------- (d) nonlinear SLIP gait-period sweep ----------------
    ax_d.set_title(r"(d) Nonlinear SLIP: $a_P$, $W_c(5)$ and $|K_{\mathrm{SLIP}}|$ vs. $T_{\mathrm{st}}$",
                   fontsize=SUB_FS)
    Tst = arr([r["T_stance_s"] for r in sweep])
    aP = arr([r["a_P"] for r in sweep])
    Wc = arr([r["gramian_1d_N5"] for r in sweep])
    Ks = np.abs(arr([r["K_SLIP_dlqr_q10_r1"] for r in sweep]))
    kk = arr([r["k"] for r in sweep]) / 1000.0

    ax_d.semilogy(Tst, aP, "-o", color=C_DEEP, lw=2.1, ms=5.2, mfc="white", mew=1.2,
                  label=r"$a_P$ (reduced eigenvalue)")
    ax_d.semilogy(Tst, Wc, "-s", color=C_TEAL, lw=1.8, ms=4.6, mfc="white", mew=1.1,
                  label=r"$W_c(5)$ (1D Gramian)")
    ax_d.axhline(1.0, color=C_GREY, lw=1.0, ls=(0, (4, 2.4)))
    ax_d.set_xlabel(r"Stance duration $T_{\mathrm{st}}$ (s)")
    ax_d.set_ylabel(r"$a_P$ / $W_c(5)$")
    ax_d.set_ylim(1e-2, 1e9)
    log_ax(ax_d)

    ax_dt = twin(ax_d)
    ax_dt.plot(Tst, Ks, "-D", color=C_CORAL, lw=2.0, ms=4.8, mfc="white", mew=1.1,
               label=r"$|K_{\mathrm{SLIP}}|$ (right axis)")
    ax_dt.set_ylabel(r"$|K_{\mathrm{SLIP}}|$ (rad per m/s)", color=C_CORAL)
    ax_dt.tick_params(axis="y", colors=C_CORAL)
    k_lo, k_hi = float(Ks.min()), float(Ks.max())
    span = (k_hi - k_lo) / 0.12
    ax_dt.set_ylim(k_lo - 0.29 * span, k_lo - 0.29 * span + span)
    ax_dk = ax_d.twiny()
    ax_dk.grid(False)
    ax_dk.spines["right"].set_visible(False)
    ax_dk.spines["top"].set_visible(True)
    ax_dk.set_xlim(ax_d.get_xlim())
    ax_dk.set_xticks(Tst)
    ax_dk.set_xticklabels([f"{v:.0f}" for v in kk], fontsize=8.0)
    ax_dk.set_xlabel(r"Leg stiffness $k$ (kN/m)", fontsize=8.8)
    ax_d.text(0.985, 0.975,
              r"$T_{\mathrm{st}}\uparrow$: $a_P\uparrow$ (less stable), "
              r"$W_c\uparrow$ (more controllable)" "\n"
              r"$|K_{\mathrm{SLIP}}|$ nearly constant; "
              rf"$\mu_{{\mathrm{{req}}}}$: ${sig(sweep[-1]['mu_req'])}\rightarrow"
              rf"{sig(sweep[0]['mu_req'])}$", transform=ax_d.transAxes, fontsize=6.9,
              ha="right", va="top", color=C_SLATE, bbox=soft_box())
    merged_legend(ax_d, ax_dt, loc="lower left", fontsize=7.0,
                  bbox_to_anchor=(0.0, 0.0))

    save(fig, "fig05_sampling_time_gramian_L3_1")


# ============================================================================
# Figure 6 - nonlinear SLIP closed loop / iso-energy manifold / model mismatch
# ============================================================================
def fig06() -> None:
    nl = E3["nonlinear_closed_loop"]
    iso = nl["cases"]["iso_energy"]
    ol = nl["cases"]["open_loop_iso_energy"]
    dep = E5["nonlinear_deployment"]

    fig = plt.figure(figsize=(13.2, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.98, 1.02])
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))

    dvs = sorted({c["dv0"] for c in iso})
    pal = [C_DEEP, C_SKY, C_SKY_L, C_GOLD, C_AMBER, C_CORAL]
    cmap_dv = {dv: pal[i % len(pal)] for i, dv in enumerate(dvs)}

    # ---------------- (a) closed loop vs open loop ----------------
    ax_a.set_title(r"(a) Closed-loop step-to-step convergence of $v_{x,k}$",
                   fontsize=SUB_FS)
    feas = [c for c in iso if c["feasible_initial_condition"]]
    conv = [c["convergence_step_tol_0p05"] for c in feas]
    n_ol_fell = sum(1 for c in ol if c.get("fell"))
    for c in iso:
        dv = c["dv0"]
        if not c["feasible_initial_condition"]:
            ax_a.plot([0], [VX_STAR + dv], marker="X", ms=8,
                      color=cmap_dv[dv], mec="#1A1A1A", mew=0.8, zorder=8)
            ax_a.text(0.985, 0.36,
                      rf"$\times$ $\Delta v_0={sig(dv, 2, True)}$ m/s: iso-energy start" "\n"
                      rf"$y_{{a,0}}={sig(c['y_apex_0'])}$ m $<l_0\cos\alpha^*$;" "\n"
                      "no flight phase, infeasible at step 0",
                      transform=ax_a.transAxes, fontsize=6.7, color=C_CORAL,
                      fontweight=BOLD, va="center", ha="right", bbox=soft_box())
            continue
        v = arr(c["vx"])
        ax_a.plot(np.arange(v.size), v, "-o", color=cmap_dv[dv], lw=1.9, ms=4.0,
                  mfc="white", mew=0.9,
                  label=rf"$\Delta v_0={sig(dv, 2, True)}$ ({c['convergence_step_tol_0p05']} step{'s' if c['convergence_step_tol_0p05'] != 1 else ''})")
    for j, c in enumerate(ol):
        v = arr(c["vx"])
        if v.size < 2:
            continue
        ax_a.plot(np.arange(v.size), v, ls=(0, (3, 2)), color=C_GREY, lw=1.3,
                  marker="v", ms=3.4, mfc="none", mew=0.9,
                  label=r"Open loop, fixed $\alpha^*$ (falls)" if j == 0 else None,
                  zorder=2)
        ax_a.plot([v.size - 1], [v[-1]], marker="X", ms=7, color=C_RED,
                  mec="white", mew=0.7, zorder=6)
    ax_a.axhline(VX_STAR, color=C_TEAL, lw=1.3, ls=(0, (4, 2.4)))
    ax_a.text(14.6, VX_STAR + 0.14, rf"$v_x^*={sig(VX_STAR)}$ m/s", fontsize=ANN_FS,
              color=C_TEAL, ha="right", va="bottom", fontweight=BOLD)
    ax_a.text(0.985, 0.62,
              rf"$K^*_{{\mathrm{{1D}}}}={sig(nl['K_1d_dlqr_rad_per_m_s'])}$ rad per m/s"
              "\n"
              rf"$\lambda_{{\mathrm{{cl}}}}={sig(nl['lam_cl_1d'])}$ (near deadbeat)"
              "\n"
              rf"Open loop: {n_ol_fell}/{len(ol)} fall" "\n"
              rf"Closed loop: {len(feas)}/{len(feas)} feasible starts" "\n"
              rf"converge in {min(conv)}–{max(conv)} steps",
              transform=ax_a.transAxes, fontsize=6.7, ha="right", va="center",
              color=C_SLATE, bbox=soft_box())
    ax_a.set_xlabel(r"Step $k$")
    ax_a.set_ylabel(r"Horizontal speed $v_{x,k}$ (m/s)")
    ax_a.set_xlim(-0.4, 15.4)
    ax_a.set_ylim(-6.6, 3.35)
    ax_a.legend(loc="lower right", fontsize=6.5, ncol=2, title="Closed loop",
                title_fontsize=6.7, bbox_to_anchor=(1.0, 0.005))

    # ---------------- (b) phase space ----------------
    ax_b.set_title(r"(b) Apex-state evolution along iso-energy parabolas", fontsize=SUB_FS)
    vgrid = np.linspace(0.6, 3.4, 400)
    E_star = PO["E_total_J"]
    ax_b.plot((E_star / M - 0.5 * vgrid ** 2) / G, vgrid, color=C_GREY, lw=1.4,
              ls=(0, (4, 2.4)),
              label=rf"Nominal level $E^*={sig(E_star)}$ J")
    seen = set()
    for c in feas:
        dv = c["dv0"]
        E0 = c["energy_target_feasibility"]["E0_J"]
        if round(E0, 6) not in seen:
            ax_b.plot((E0 / M - 0.5 * vgrid ** 2) / G, vgrid, color=C_TEAL, lw=1.1,
                      ls=(0, (1.8, 1.8)), alpha=0.85,
                      label=r"Shifted levels $E_0=E^*+\frac{1}{2}m\Delta v_0^2$"
                      if not seen else None)
            seen.add(round(E0, 6))
        ya, vx = arr(c["y_apex"]), arr(c["vx"])
        ax_b.plot(ya, vx, "-o", color=cmap_dv[dv], lw=1.7, ms=3.6, mfc="white",
                  mew=0.85, label=rf"$\Delta v_0={sig(dv, 2, True)}$")
        ax_b.plot([ya[0]], [vx[0]], marker="o", ms=6.4, color=cmap_dv[dv],
                  mec="#1A1A1A", mew=0.8, zorder=8)
    ax_b.plot([YA_STAR], [VX_STAR], marker="*", ms=15,
              mfc=C_GOLD, mec="#1A1A1A", mew=0.9, zorder=10)
    ax_b.annotate("Nominal fixed point\n"
                  rf"$(y_a^*,v_x^*)=({sig(YA_STAR)},\ {sig(VX_STAR)})$",
                  xy=(YA_STAR, VX_STAR),
                  xytext=(0.655, 2.55), fontsize=ANN_FS, color="#1A1A1A",
                  fontweight=BOLD, ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color="#1A1A1A", lw=0.95),
                  bbox=soft_box())
    y_td = L0 * np.cos(PO["alpha_star_rad"])
    ax_b.axvline(y_td, color=C_RED, lw=1.2, ls="-")
    ax_b.axvspan(0.40, y_td, color=C_RED, alpha=0.10, zorder=0)
    ax_b.text(y_td + 0.006, 0.93, "No flight phase for\n"
              rf"$y_a<l_0\cos\alpha^*={sig(y_td)}$ m",
              fontsize=ANN_FS, color=C_RED, ha="left", va="bottom")
    ax_b.set_xlabel(r"Apex height $y_{a,k}$ (m)")
    ax_b.set_ylabel(r"Horizontal speed $v_{x,k}$ (m/s)")
    ax_b.set_xlim(0.42, 0.80)
    ax_b.set_ylim(0.85, 3.95)
    ax_b.legend(loc="upper right", fontsize=6.6, ncol=2,
                bbox_to_anchor=(1.0, 1.005))

    # ---------------- (c) deployment model mismatch ----------------
    ax_c.set_title("(c) Deployed DLQR: exact SLIP vs. simplified LIP",
                   fontsize=SUB_FS)
    rq_sel = sorted({c["r_over_q"] for c in dep["cases"]})
    rq0 = 0.05 if any(abs(r - 0.05) < 1e-12 for r in rq_sel) else rq_sel[0]
    cases = [c for c in dep["cases"] if abs(c["r_over_q"] - rq0) < 1e-12]
    pal_c = [C_DEEP, C_SKY, C_GOLD, C_AMBER, C_CORAL, C_TEAL]
    cmapc = {dv: pal_c[i] for i, dv in enumerate(sorted({c["dv0"] for c in cases}))}
    n_fell_lip = 0
    conv_slip = []
    for c in cases:
        dv = c["dv0"]
        s = c["slip_dlqr_analytic_law"]
        v = arr(s["vx"])
        conv_slip.append(s["convergence_step_tol_0p05"])
        ax_c.plot(np.arange(v.size), v, "-o", color=cmapc[dv], lw=1.9, ms=4.0,
                  mfc="white", mew=0.9, zorder=6)
        li = c["slip_lip_analytic_law"]
        vl = arr(li["vx"])
        ax_c.plot(np.arange(vl.size), vl, ls=(0, (3, 2)), color=cmapc[dv], lw=1.4,
                  marker="v", ms=3.8, mfc="none", mew=1.0, alpha=0.95, zorder=4)
        if li["fell"]:
            n_fell_lip += 1
            ax_c.plot([vl.size - 1], [vl[-1]], marker="X", ms=8, color=C_RED,
                      mec="white", mew=0.7, zorder=9)
    ax_c.axhline(VX_STAR, color=C_TEAL, lw=1.3, ls=(0, (4, 2.4)))
    ax_c.text(15.3, VX_STAR + 0.16, rf"$v_x^*={sig(VX_STAR)}$ m/s", fontsize=ANN_FS,
              color=C_TEAL, ha="right", va="bottom", fontweight=BOLD)
    handles = [Line2D([], [], color=cmapc[c["dv0"]], lw=1.9, marker="o", ms=4.0,
                      mfc="white", mew=0.9, label=rf"$\Delta v_0={sig(c['dv0'], 2, True)}$")
               for c in cases]
    handles += [
        Line2D([], [], color=C_SLATE, lw=1.9, marker="o", ms=4.0, mfc="white",
               mew=0.9, label=rf"Exact SLIP DLQR (converges $\leq{max(conv_slip)}$ steps)"),
        Line2D([], [], color=C_SLATE, lw=1.4, ls=(0, (3, 2)), marker="v", ms=3.8,
               mfc="none", mew=1.0, label=r"LIP DLQR ($\times$ = fall)"),
    ]
    gm = cases[0]["gain_mismatch"]
    a_lip, a_P = gm["a_lip_vs_a_P"]
    b_lip_l0, b_P = gm["b_lip_l0_vs_b_P"]
    ax_c.text(0.015, 0.025,
              rf"$a_{{\mathrm{{lip}}}}={sig(a_lip)}$ vs. $a_P={sig(a_P)}$ "
              rf"(${pct(abs(a_lip/a_P-1))}$ low)" "\n"
              rf"$b_{{\mathrm{{lip}}}}l_0={sig(b_lip_l0)}$ vs. $b_P={sig(b_P)}$ "
              rf"(${sig(abs(b_P/b_lip_l0))}\times$ low)" "\n"
              rf"Gain mismatch ${pct(gm['relative_gain_mismatch'])}$: LIP law falls in "
              rf"{n_fell_lip}/{len(cases)} cases;" "\n"
              rf"SLIP law converges in {len(cases)}/{len(cases)}",
              transform=ax_c.transAxes, fontsize=6.7, ha="left", va="bottom",
              color=C_SLATE, bbox=soft_box())
    ax_c.set_xlabel(r"Step $k$")
    ax_c.set_ylabel(r"Horizontal speed $v_{x,k}$ (m/s)")
    ax_c.set_xlim(-0.4, 15.4)
    ax_c.set_ylim(-6.2, 5.6)
    ax_c.legend(handles=handles, loc="upper center", fontsize=6.6, ncol=2,
                bbox_to_anchor=(0.50, 1.005))

    save(fig, "fig06_nonlinear_slip_closed_loop_and_L2a")


# ============================================================================
# Figure 7 - friction cone and ADFC-MPC
# ============================================================================
CTRL_META = [
    ("1_unconstrained_dlqr", "Unconstrained DLQR", C_GREY, (0, (4, 2)), 1.5),
    ("2_clamped_dlqr", "Clamped DLQR", C_SKY_L, (0, (1.8, 1.8)), 1.5),
    ("3_high_R_dlqr", r"High-$R$ DLQR", C_GOLD, (0, (5, 1.6, 1.2, 1.6)), 1.5),
    ("4_static_cone_mpc", "Static-cone MPC", C_SKY, (0, (3, 1.4)), 1.6),
    ("5_adfc_mpc_ours", LBL_ADFC, C_CORAL, "-", 2.6),
]
CTRL_NAME = {k: lab for k, lab, *_ in CTRL_META}


def fig07() -> None:
    wf = E6["stance_friction_waveforms"]
    rows = E6["five_controller_comparison"]
    mu_ref = wf["mu_limit"]
    cond = wf["condition"]
    dv_sel = cond["dv0"]
    mu_sel = cond["mu"]

    fig = plt.figure(figsize=(12.0, 8.4))
    gs = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    def pick(mu, ctrl, scenario="iso_energy", dv0=dv_sel):
        for r in rows:
            if (abs(r["mu"] - mu) < 1e-12 and r["controller"] == ctrl
                    and r["scenario"] == scenario and abs(r["dv0"] - dv0) < 1e-12):
                return r
        raise KeyError((mu, ctrl, scenario, dv0))

    # ---------------- (a) stance friction-ratio waveform ----------------
    ax_a.set_title(rf"(a) Stance friction-ratio waveform "
                   rf"($\Delta v_0={sig(dv_sel, 2, True)}$ m/s, $\mu={sig(mu_sel, 2)}$)",
                   fontsize=SUB_FS)
    T_ref = wf["by_controller"]["1_unconstrained_dlqr"]["T_stance"]
    peaks = {}
    for key, lab, c, ls, lw in CTRL_META:
        w = wf["by_controller"][key]
        t, fr = arr(w["t"]), arr(w["friction_ratio"])
        peaks[key] = float(np.max(fr))
        ax_a.plot(t, fr, ls=ls, color=c, lw=lw,
                  label=rf"{lab} (peak ${sig(peaks[key])}$)",
                  zorder=7 if key.startswith("5") else 4)
    ax_a.axhline(mu_ref, color=C_RED, lw=2.0)
    ax_a.axhspan(mu_ref, 0.66, color=C_RED, alpha=0.13, zorder=0)
    ax_a.text(0.168, 0.650, rf"Lift-off slip region $|F_x/F_z|>\mu={sig(mu_ref, 2)}$",
              fontsize=ANN_FS, color=C_RED, ha="right", va="top", fontweight=BOLD)
    mu_td = float(arr(wf["by_controller"]["1_unconstrained_dlqr"]["friction_ratio"])[0])
    ax_a.annotate(rf"Touchdown $\mu_{{\mathrm{{td}}}}={sig(mu_td)}\ll\mu$" "\n"
                  "(invisible to a static cone)",
                  xy=(0.0, mu_td), xytext=(0.010, 0.170), fontsize=ANN_FS,
                  color=C_TEAL, fontweight=BOLD, va="center",
                  arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95),
                  bbox=soft_box(alpha=0.95))
    coinc = [CTRL_NAME[k] for k in ("1_unconstrained_dlqr", "2_clamped_dlqr",
                                    "4_static_cone_mpc")
             if abs(peaks[k] - peaks["1_unconstrained_dlqr"]) < 1e-9]
    ax_a.annotate(rf"Lift-off ($t=T_{{\mathrm{{st}}}}$) breach: "
                  rf"${sig(peaks['1_unconstrained_dlqr'])}$" "\n"
                  rf"({len(coinc)} baselines coincide)",
                  xy=(T_ref, peaks["1_unconstrained_dlqr"]),
                  xytext=(0.098, 0.545), fontsize=ANN_FS, color=C_RED,
                  fontweight=BOLD, ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
                  bbox=soft_box())
    ax_a.annotate(rf"ADFC-MPC $\leq{sig(peaks['5_adfc_mpc_ours'])}$ throughout",
                  xy=(wf["by_controller"]["5_adfc_mpc_ours"]["T_stance"],
                      peaks["5_adfc_mpc_ours"]),
                  xytext=(0.045, 0.300), fontsize=ANN_FS, color=C_CORAL,
                  fontweight=BOLD, ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.0),
                  bbox=soft_box())
    ax_a.set_xlabel(r"Stance time $t$ (s)")
    ax_a.set_ylabel(r"Friction ratio $|F_x(t)/F_z(t)|$")
    ax_a.set_xlim(0, 0.172)
    ax_a.set_ylim(0.0, 0.66)
    ax_a.legend(loc="lower right", fontsize=6.8, ncol=1, bbox_to_anchor=(1.0, 0.0))

    # ---------------- (b) speed tracking ----------------
    ax_b.set_title(rf"(b) Horizontal-speed tracking "
                   rf"($\mu={sig(mu_sel, 2)}$, $\Delta v_0={sig(dv_sel, 2, True)}$ m/s)",
                   fontsize=SUB_FS)
    for key, lab, c, ls, lw in CTRL_META:
        r = pick(mu_sel, key)
        v = arr(r["vx"])
        ax_b.plot(np.arange(v.size), v, ls=ls, color=c, lw=lw, marker="o",
                  ms=3.6 if key.startswith("5") else 2.8, mfc="white", mew=0.8,
                  label=rf"{lab} ($J={sig(r['J_total'])}$)",
                  zorder=7 if key.startswith("5") else 4)
    n_steps = len(pick(mu_sel, "5_adfc_mpc_ours")["mu_max_per_step"])
    ax_b.axhline(VX_STAR, color=C_TEAL, lw=1.3, ls=(0, (4, 2.4)))
    ax_b.text(n_steps - 0.2, VX_STAR + 0.022, rf"$v_x^*={sig(VX_STAR)}$ m/s",
              fontsize=ANN_FS, color=C_TEAL, ha="right", va="bottom", fontweight=BOLD)
    ax_b.set_xlabel(r"Step $k$")
    ax_b.set_ylabel(r"Horizontal speed $v_{x,k}$ (m/s)")
    ax_b.set_xlim(-0.3, n_steps + 0.3)
    feas_keys = [k for k, *_ in CTRL_META if pick(mu_sel, k)["n_violating_steps"] == 0]
    j_adfc = pick(mu_sel, "5_adfc_mpc_ours")["J_total"]
    j_dlqr = pick(mu_sel, "1_unconstrained_dlqr")["J_total"]
    only = feas_keys == ["5_adfc_mpc_ours"]
    ax_b.text(0.985, 0.035,
              ("ADFC-MPC: only friction-feasible policy;" if only else
               "ADFC-MPC: friction-feasible at every step;") + "\n"
              rf"$J={sig(j_adfc)}$ vs. ${sig(j_dlqr)}$ (unconstrained DLQR)",
              transform=ax_b.transAxes, fontsize=6.9, ha="right", va="bottom",
              color=C_SLATE, bbox=soft_box())
    ax_b.legend(loc="lower right", fontsize=6.8, bbox_to_anchor=(1.0, 0.17))

    # ---------------- (c) per-step peak friction ratio ----------------
    ax_c.set_title(r"(c) Per-step peak friction ratio",
                   fontsize=SUB_FS)
    for key, lab, c, ls, lw in CTRL_META:
        r = pick(mu_sel, key)
        mm = arr(r["mu_max_per_step"])
        nv = r["n_violating_steps"]
        ax_c.plot(np.arange(mm.size), mm, ls=ls, color=c, lw=lw, marker="s",
                  ms=4.2 if key.startswith("5") else 3.2, mfc="white", mew=0.85,
                  label=rf"{lab} ({nv} violation{'s' if nv != 1 else ''})",
                  zorder=7 if key.startswith("5") else 4)
    ax_c.axhline(mu_sel, color=C_RED, lw=2.0)
    ax_c.axhspan(mu_sel, 0.60, color=C_RED, alpha=0.13, zorder=0)
    ax_c.text(n_steps + 0.1, mu_sel + 0.005, rf"Friction limit $\mu={sig(mu_sel, 2)}$",
              fontsize=ANN_FS, color=C_RED, ha="right", va="bottom", fontweight=BOLD)
    ax_c.axhline(PO["mu_req"], color=C_GREY, lw=1.1, ls=(0, (4, 2.4)))
    ax_c.text(n_steps + 0.1, PO["mu_req"] + 0.003,
              rf"Nominal $\mu_{{\mathrm{{req}}}}={sig(PO['mu_req'])}$", fontsize=ANN_FS,
              color=C_GREY, ha="right", va="bottom")
    ax_c.set_xlabel(r"Step $k$")
    ax_c.set_ylabel(r"Peak friction ratio $|F_x/F_z|$ per stance")
    ax_c.set_xlim(-0.3, n_steps + 0.3)
    ax_c.set_ylim(0.28, 0.60)
    ax_c.legend(loc="upper right", fontsize=6.8)

    # ---------------- (d) grouped bars across friction coefficients ----------------
    mus = sorted({r["mu"] for r in rows})
    ax_d.set_title(r"(d) Friction-cone violations and cumulative cost across $\mu$",
                   fontsize=SUB_FS)
    nctl = len(CTRL_META)
    width = 0.148
    xg = np.arange(len(mus))
    for i, (key, lab, c, ls, lw) in enumerate(CTRL_META):
        nv = [pick(m, key)["n_violating_steps"] for m in mus]
        off = (i - (nctl - 1) / 2) * width
        bars = ax_d.bar(xg + off, nv, width=width * 0.92, color=c,
                        edgecolor="white", linewidth=0.7, zorder=3,
                        label=lab, hatch="//" if key.startswith("5") else None)
        for b, v in zip(bars, nv):
            ax_d.text(b.get_x() + b.get_width() / 2, v + 0.045, str(v),
                      fontsize=6.9, ha="center", va="bottom",
                      fontweight=BOLD, color=c if v else C_TEAL)
    ax_d.set_xticks(xg)
    ax_d.set_xticklabels([rf"$\mu={sig(m, 2)}$" for m in mus])
    ax_d.set_xlabel(rf"Ground friction coefficient ($\Delta v_0={sig(dv_sel, 2, True)}$ m/s, "
                    rf"iso-energy, {n_steps} steps)")
    ax_d.set_ylabel("Friction-cone violating steps")
    ax_d.set_ylim(0, 6.0)
    ax_d.set_yticks([0, 1, 2, 3])

    ax_dt = twin(ax_d)
    for i, (key, lab, c, ls, lw) in enumerate(CTRL_META):
        Js = [pick(m, key)["J_total"] for m in mus]
        off = (i - (nctl - 1) / 2) * width
        ax_dt.plot(xg + off, Js, ls="none", marker="D", ms=5.2, mfc="white",
                   mec=c, mew=1.5, zorder=9)
    ax_dt.set_ylabel(r"Cumulative cost $J_{\mathrm{total}}$ (diamonds)", color=C_SLATE)
    ax_dt.set_ylim(5.2, 8.6)
    j5 = [pick(m, "5_adfc_mpc_ours")["J_total"] for m in mus]
    j1 = [pick(m, "1_unconstrained_dlqr")["J_total"] for m in mus]
    nv5 = sum(pick(m, "5_adfc_mpc_ours")["n_violating_steps"] for m in mus)
    cheaper = [m for m, a, b in zip(mus, j5, j1) if a < b]
    cheap_txt = ("; lower $J$ than DLQR for $\\mu\\in\\{" +
                 ",\\,".join(sig(m, 2) for m in cheaper) + "\\}$") if cheaper else ""
    ax_dt.text(0.5, 0.975,
               (f"ADFC-MPC: {nv5} violations over all $\\mu$" if nv5 else
                "ADFC-MPC: zero violations for every $\\mu$") + cheap_txt + "\n"
               + "$J$ (ADFC-MPC / DLQR): "
               + ",  ".join(rf"${sig(a)}$ / ${sig(b)}$" for a, b in zip(j5, j1)),
               transform=ax_dt.transAxes, fontsize=6.8, ha="center", va="top",
               color=C_SLATE, bbox=soft_box())
    ax_d.legend(loc="upper center", fontsize=6.8, ncol=3, frameon=False,
                bbox_to_anchor=(0.50, -0.165))

    save(fig, "fig07_friction_cone_adfc_mpc_L2b")


# ============================================================================
# Figure 8 - constrained LQR vs MPC: terminal weight / RoA / online cost
# ============================================================================
def fig08() -> None:
    ue = E7["unconstrained_equivalence"]
    cc = E7["constrained_comparison"]
    mu_set = E7["setup"]["mu"]

    fig = plt.figure(figsize=(13.2, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.04, 0.98, 1.0])
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))

    Np = arr([r["Np"] for r in ue["rows"]])

    # ---------------- (a) terminal weight ----------------
    ax_a.set_title(r"(a) Effect of terminal weight $P_f$", fontsize=SUB_FS)
    fl = 1e-18
    eq_raw = arr([r["PN_eq_Q"]["abs_err_u0_vs_dlqr"] for r in ue["rows"]])
    eq = np.maximum(eq_raw, fl)
    ed = np.maximum(arr([r["PN_eq_P_DARE"]["abs_err_u0_vs_dlqr"]
                         for r in ue["rows"]]), fl)
    ax_a.semilogy(Np, eq, "-o", color=C_DEEP, lw=2.0, ms=5.4, mfc="white", mew=1.3,
                  label=r"$P_f=Q$: $|u_0^{\mathrm{MPC}}-u_0^{\mathrm{DLQR}}|$")
    ax_a.semilogy(Np, ed, "-D", color=C_CORAL, lw=2.1, ms=5.6, mfc="white", mew=1.3,
                  label=r"$P_f=P_{\mathrm{DARE}}$: exactly 0")
    ax_a.axhline(EPS_MACH, color=C_GREY, lw=1.0, ls=(0, (4, 2.4)))
    ax_a.text(Np[-1], EPS_MACH * 1.4, rf"$\varepsilon_{{\mathrm{{mach}}}}={sig(EPS_MACH)}$",
              fontsize=ANN_FS, color=C_GREY, ha="right", va="bottom")
    ax_a.set_xlabel(r"Prediction horizon $N_p$")
    ax_a.set_ylabel(r"First-control error $|\Delta u_0|$ (unconstrained)")
    ax_a.set_xticks(Np)
    ax_a.set_xlim(0, Np[-1] + 1.5)
    ax_a.set_ylim(fl, 1e-1)
    log_ax(ax_a)
    zero_idx = np.nonzero(eq_raw == 0.0)[0]
    zero_txt = rf"$N_p\geq{int(Np[zero_idx[0]])}$: 0" if zero_idx.size else ""
    ax_a.annotate(rf"$P_f=Q$ truncation error $\propto\rho(A_{{\mathrm{{cl}}}})^{{2N_p}}$"
                  "\n" rf"$N_p={int(Np[0])}$: ${sig(eq[0])}$;  " + zero_txt,
                  xy=(Np[0], eq[0]), xytext=(0.52, 0.47), textcoords=ax_a.transAxes,
                  fontsize=ANN_FS,
                  color=C_DEEP, fontweight=BOLD, va="center", ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_DEEP, lw=0.95),
                  bbox=soft_box())

    ax_at = twin(ax_a)
    cost_adfc = arr([r["adfc_mpc_PfPDARE_ours"]["closed_loop_cost_dv0_minus0p8"]
                     for r in cc])
    cost_stat = arr([r["mpc_PfQ_static_cone"]["closed_loop_cost_dv0_minus0p8"]
                     for r in cc])
    Npc = arr([r["Np"] for r in cc])
    ax_at.plot(Npc, cost_stat, "-s", color=C_SKY, lw=1.5, ms=4.2, mfc="white",
               mew=1.0, label=r"Constrained $J$ (right): static-cone MPC")
    ax_at.plot(Npc, cost_adfc, "-^", color=C_AMBER, lw=1.7, ms=4.6, mfc="white",
               mew=1.0, label=r"Constrained $J$ (right): ADFC-MPC (Proposed)")
    ax_at.set_ylabel(r"Closed-loop cost $J$ ($\Delta v_0=-0.8$ m/s)", color=C_SLATE)
    ax_at.set_ylim(6.70, 7.45)
    merged_legend(ax_a, ax_at, loc="upper right", fontsize=6.6)

    # ---------------- (b) region of attraction ----------------
    ax_b.set_title(rf"(b) Friction-feasible region of attraction ($\mu={sig(mu_set, 2)}$)",
                   fontsize=SUB_FS)
    ref = cc[0]
    bars_cfg = [
        ("Clamped DLQR", "clamped_dlqr", C_GREY),
        ("Static-cone MPC", "mpc_PfQ_static_cone", C_SKY),
        ("ADFC-MPC\n(Proposed)", "adfc_mpc_PfPDARE_ours", C_CORAL),
    ]
    ypos = np.arange(len(bars_cfg))[::-1]
    for yp, (lab, key, c) in zip(ypos, bars_cfg):
        roa = ref[key]["region_of_attraction"]["friction_feasible"]
        lo, hi, w = roa["dv_min"], roa["dv_max"], roa["width"]
        ax_b.barh(yp, hi - lo, left=lo, height=0.44, color=c, edgecolor="white",
                  linewidth=0.9, zorder=3,
                  hatch="//" if key.startswith("adfc") else None)
        ax_b.text(hi + 0.04, yp, rf"${sig(w)}$ m/s", fontsize=7.8, va="center",
                  ha="left", fontweight=BOLD, color=c)
        ax_b.text(lo + 0.03, yp, rf"$[{sig(lo, 4, True)},\ {sig(hi, 4, True)}]$", fontsize=7.0,
                  va="center", ha="left", color="white", fontweight=BOLD, zorder=5)
    ff = lambda k: ref[k]["region_of_attraction"]["friction_feasible"]
    w_base = ff("clamped_dlqr")["width"]
    w_adfc = ff("adfc_mpc_PfPDARE_ours")["width"]
    lo_adfc = ff("adfc_mpc_PfPDARE_ours")["dv_min"]
    lo_base = ff("clamped_dlqr")["dv_min"]
    hi_adfc = ff("adfc_mpc_PfPDARE_ours")["dv_max"]
    ax_b.annotate("", xy=(lo_adfc, 0.36), xytext=(lo_base, 0.36),
                  arrowprops=dict(arrowstyle="<|-|>", color=C_RED, lw=1.5,
                                  mutation_scale=10))
    ax_b.text((lo_adfc + lo_base) / 2, 0.43,
              rf"$\Delta v_0<0$ side: $+{sig(abs(lo_adfc-lo_base))}$ m/s",
              fontsize=ANN_FS, color=C_RED, ha="center", va="bottom",
              fontweight=BOLD)
    ax_b.axvline(0.0, color="#999999", lw=0.9)
    ax_b.set_yticks(ypos)
    ax_b.set_yticklabels([b[0] for b in bars_cfg], fontsize=8.4)
    ax_b.set_xlabel(r"Initial speed perturbation $\Delta v_0$ (m/s)")
    ax_b.set_xlim(-1.38, 1.05)
    ax_b.set_ylim(-0.85, 2.45)
    ax_b.grid(axis="y", visible=False)
    grid = sorted(float(k) for k in ref["clamped_dlqr"]["region_of_attraction"]["grid_detail"])
    same_w = [int(r["Np"]) for r in cc
              if abs(r["adfc_mpc_PfPDARE_ours"]["region_of_attraction"]
                     ["friction_feasible"]["width"] - w_adfc) < 1e-12]
    sat_lo = ff("adfc_mpc_PfPDARE_ours")["dv_min_grid_saturated"]
    ax_b.text(0.985, 0.025,
              rf"ADFC-MPC ${sig(w_adfc)}$ vs. baseline ${sig(w_base)}$ m/s "
              rf"(${pct(w_adfc/w_base-1, signed=True)}$)" "\n"
              rf"$N_p\leq{max(same_w)}$; lower end "
              + (rf"reaches scan bound ${sig(grid[0], 2, True)}$" if sat_lo else
                 rf"${sig(lo_adfc, 4, True)}$")
              + rf", upper end ${sig(hi_adfc, 4, True)}$",
              transform=ax_b.transAxes, fontsize=6.8, ha="right", va="bottom",
              color=C_SLATE, bbox=soft_box())

    # ---------------- (c) online solve time ----------------
    ax_c.set_title(r"(c) Online solve time per step vs. $N_p$", fontsize=SUB_FS)
    T_step_ms = PO["T_step_s"] * 1e3
    ms_cfg = [
        ("Clamped DLQR (baseline)", "clamped_dlqr", C_GREY, "-o"),
        ("Static-cone MPC (baseline)", "mpc_PfQ_static_cone", C_SKY, "-s"),
        (LBL_ADFC, "adfc_mpc_PfPDARE_ours", C_CORAL, "-D"),
    ]
    for lab, key, c, mk in ms_cfg:
        ms = arr([r[key]["mean_solve_ms_per_step"] for r in cc])
        ax_c.plot(Npc, ms, mk, color=c, lw=2.2 if key.startswith("adfc") else 1.6,
                  ms=5.2, mfc="white", mew=1.2, label=lab,
                  zorder=7 if key.startswith("adfc") else 4)
    ax_c.axhline(T_step_ms, color=C_RED, lw=1.8)
    ax_c.axhspan(T_step_ms, 900, color=C_RED, alpha=0.11, zorder=0)
    ax_c.text(Npc[-1], T_step_ms * 1.06,
              rf"Stride period $T_{{\mathrm{{step}}}}={sig(T_step_ms)}$ ms (real-time limit)",
              fontsize=ANN_FS, color=C_RED, ha="right", va="bottom",
              fontweight=BOLD)
    ms_adfc = arr([r["adfc_mpc_PfPDARE_ours"]["mean_solve_ms_per_step"] for r in cc])
    ax_c.annotate(rf"$N_p={int(Npc[-1])}$: ${sig(ms_adfc[-1])}$ ms" "\n"
                  rf"(${pct(ms_adfc[-1]/T_step_ms)}$ of $T_{{\mathrm{{step}}}}$;" "\n"
                  rf"margin ${sig(T_step_ms/ms_adfc[-1])}\times$)",
                  xy=(Npc[-1], ms_adfc[-1]), xytext=(0.50, 0.62),
                  textcoords=ax_c.transAxes, fontsize=ANN_FS,
                  color=C_CORAL, fontweight=BOLD, ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.0),
                  bbox=soft_box())
    ax_c.set_yscale("log")
    ax_c.set_xlabel(r"Prediction horizon $N_p$")
    ax_c.set_ylabel("Mean solve time per step (ms)")
    ax_c.set_xticks(Npc)
    ax_c.set_xlim(0, Npc[-1] + 1.5)
    ax_c.set_ylim(1.0, 900)
    log_ax(ax_c)
    ax_c.legend(loc="lower right", fontsize=7.0, bbox_to_anchor=(1.0, 0.02))

    save(fig, "fig08_constrained_lqr_vs_mpc_L3_2")


# ============================================================================
# Figure 9 - terrain step / active stiffness modulation (2-input SLIP)
# ============================================================================
def fig09() -> None:
    e1 = E8["experiment_1_single_step_down"]
    e2 = E8["experiment_2_random_rough_terrain"]
    mc = e2["monte_carlo"]
    pas, act = e1["passive_1input"], e1["actuated_2input"]
    dec = E8["actuated_model"]["input_channel_decoupling"]

    fig = plt.figure(figsize=(11.8, 8.4))
    gs = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    k_step = e1["step_at_index"]
    dyg = e1["dy_ground_m"]
    n_a = len(pas["vx"]) - 1

    # ---------------- (a) speed after step-down ----------------
    ax_a.set_title(rf"(a) Horizontal speed after a ${sig(dyg*100, 2)}$ cm terrain step",
                   fontsize=SUB_FS)
    for node, lab, c, ls, lw in (
        (pas, LBL_PAS + r" (foot angle $\alpha$)", C_GREY, (0, (4, 2)), 1.8),
        (act, LBL_ACT + r" ($\alpha+\Delta k$)", C_CORAL, "-", 2.4),
    ):
        v = arr(node["vx"])
        ax_a.plot(np.arange(v.size), v, ls=ls, color=c, lw=lw, marker="o", ms=3.8,
                  mfc="white", mew=0.9, label=lab)
    ax_a.axhline(VX_STAR, color=C_TEAL, lw=1.3, ls=(0, (4, 2.4)))
    ax_a.axvline(k_step, color=C_AMBER, lw=1.5)
    ax_a.axvspan(k_step, n_a, color=C_AMBER, alpha=0.07, zorder=0)
    ax_a.text(k_step + 0.25, 2.071,
              rf"Step-down $\Delta y_g={sig(dyg*100, 2)}$ cm at $k={k_step}$",
              fontsize=ANN_FS, color=C_AMBER, ha="left", va="top", fontweight=BOLD)
    ax_a.text(0.2, VX_STAR + 0.0025, rf"$v_x^*={sig(VX_STAR)}$ m/s", fontsize=ANN_FS,
              color=C_TEAL, ha="left", va="bottom", fontweight=BOLD)
    ax_a.annotate(rf"Passive residual $\Delta v_x={sig(pas['final_dvx_m_s'], 4, True)}$ m/s"
                  "\n(locked on shifted energy level)",
                  xy=(n_a - 2.5, arr(pas["vx"])[-1]), xytext=(0.62, 0.23),
                  textcoords=ax_a.transAxes,
                  fontsize=ANN_FS, color=C_GREY, fontweight=BOLD, ha="center",
                  va="center",
                  arrowprops=dict(arrowstyle="->", color=C_GREY, lw=0.95),
                  bbox=soft_box())
    ax_a.annotate(rf"Active: $\Delta v_x={sig(act['final_dvx_m_s'], 4, True)}$ m/s",
                  xy=(n_a - 2.0, arr(act["vx"])[-1]), xytext=(0.62, 0.80),
                  textcoords=ax_a.transAxes,
                  fontsize=ANN_FS, color=C_CORAL, fontweight=BOLD, ha="center",
                  va="center",
                  arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.95),
                  bbox=soft_box())
    ax_a.set_xlabel(r"Step $k$")
    ax_a.set_ylabel(r"Horizontal speed $v_{x,k}$ (m/s)")
    ax_a.set_xlim(-0.4, n_a + 0.4)
    ax_a.set_ylim(1.915, 2.075)
    ax_a.legend(loc="lower center", fontsize=7.0, ncol=1,
                bbox_to_anchor=(0.50, -0.005))

    # ---------------- (b) apex-height deviation and energy offset ----------------
    ax_b.set_title(r"(b) Apex-height deviation $\Delta y_{a,k}$ and energy offset $\Delta E_k$",
                   fontsize=SUB_FS)
    for node, lab, c, ls, lw in (
        (pas, "Passive", C_GREY, (0, (4, 2)), 1.8),
        (act, "Active (Proposed)", C_CORAL, "-", 2.4),
    ):
        dy = arr(node["dy_apex"])
        ax_b.plot(np.arange(dy.size), dy, ls=ls, color=c, lw=lw, marker="o", ms=3.8,
                  mfc="white", mew=0.9, label=rf"{lab}: $\Delta y_{{a,k}}$")
    ax_b.axhline(0.0, color="#999999", lw=0.9)
    hb = e1["steady_state_height_error_theory_m"]
    ax_b.axhline(hb, color=C_SKY, lw=1.1, ls=(0, (1.8, 1.8)))
    ax_b.text(n_a + 0.3, hb - 0.0012,
              rf"Theoretical offset $|\Delta y_g|={sig(hb)}$ m",
              fontsize=ANN_FS, color=C_SKY, ha="right", va="top")
    ax_b.axvline(k_step, color=C_AMBER, lw=1.5)
    ax_b.annotate(rf"Passive: permanent ${sig(pas['final_dy_apex_m'], 4, True)}$ m",
                  xy=(n_a - 2.5, arr(pas["dy_apex"])[-1]), xytext=(0.62, 0.91),
                  textcoords=ax_b.transAxes,
                  fontsize=ANN_FS, color=C_GREY, fontweight=BOLD, ha="center",
                  va="center",
                  arrowprops=dict(arrowstyle="->", color=C_GREY, lw=0.95),
                  bbox=soft_box())
    ax_b.annotate(rf"Active: ${sig(act['final_dy_apex_m'], 4, True)}$ m",
                  xy=(n_a - 2.5, arr(act["dy_apex"])[-1]), xytext=(0.62, 0.40),
                  textcoords=ax_b.transAxes,
                  fontsize=ANN_FS, color=C_CORAL, fontweight=BOLD, ha="center",
                  va="center",
                  arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.95),
                  bbox=soft_box())
    ax_b.set_xlabel(r"Step $k$")
    ax_b.set_ylabel(r"Apex-height deviation $\Delta y_{a,k}$ (m)")
    ax_b.set_xlim(-0.4, n_a + 0.4)
    ax_b.set_ylim(-0.030, 0.075)

    ax_bt = twin(ax_b)
    for node, c, ls, lab in ((pas, C_SLATE, (0, (1.6, 1.6)), "Passive"),
                             (act, C_TEAL, (0, (5, 1.6, 1.2, 1.6)), "Active")):
        dE = arr(node["energy_abs_offset_J"])
        ax_bt.plot(np.arange(dE.size), dE, ls=ls, color=c, lw=1.6,
                   label=rf"{lab}: $\Delta E_k$ (right axis)")
    ax_bt.set_ylabel(r"Mechanical-energy offset $\Delta E_k$ (J)", color=C_SLATE)
    # align the zero of both axes; put mg|dy_g| at ~55 % height (clear of dy curves)
    z0 = 0.030 / 0.105
    span_E = M * G * abs(dyg) / (0.55 - z0)
    ax_bt.set_ylim(-z0 * span_E, (1 - z0) * span_E)
    ax_bt.axhline(M * G * abs(dyg), color=C_SLATE, lw=0.9, ls=(0, (3, 2)), alpha=0.7)
    ax_bt.text(n_a, M * G * abs(dyg) - 0.18,
               rf"$mg|\Delta y_g|={sig(M*G*abs(dyg))}$ J (passive, constant)",
               fontsize=ANN_FS, color=C_SLATE, ha="right", va="top",
               fontweight=BOLD)
    merged_legend(ax_b, ax_bt, loc="lower center", fontsize=6.8, ncol=2,
                  bbox_to_anchor=(0.50, -0.005))

    # ---------------- (c) phase plane and channel decoupling ----------------
    ax_c.set_title(r"(c) Phase-plane trajectories and orthogonal $\alpha$ / $\Delta k$ channels",
                   fontsize=SUB_FS)
    E_star = PO["E_total_J"]
    dE_off = M * G * abs(dyg)
    vg = np.linspace(1.93, 2.10, 300)
    ax_c.plot((E_star / M - 0.5 * vg ** 2) / G, vg, color=C_GREY, lw=1.5,
              ls=(0, (4, 2.4)), label=rf"Nominal level $E^*={sig(E_star)}$ J")
    ax_c.plot(((E_star + dE_off) / M - 0.5 * vg ** 2) / G, vg, color=C_RED, lw=1.5,
              ls=(0, (1.8, 1.8)),
              label=rf"Shifted level $E'=E^*+{sig(dE_off)}$ J")
    for node, lab, c, ls, lw in (
        (pas, LBL_PAS + " (locked on shifted level)", C_GREY, (0, (4, 2)), 1.9),
        (act, LBL_ACT + r" (crosses levels via $\mathbf{b}_{\Delta k}$)", C_CORAL, "-", 2.4),
    ):
        ya, vx = arr(node["y_apex"]), arr(node["vx"])
        ax_c.plot(ya, vx, ls=ls, color=c, lw=lw, marker="o", ms=3.6, mfc="white",
                  mew=0.9, label=lab, zorder=5)
    ax_c.plot([YA_STAR], [VX_STAR], marker="*", ms=15,
              mfc=C_GOLD, mec="#1A1A1A", mew=0.9, zorder=10)
    ax_c.annotate("Nominal fixed point", xy=(YA_STAR, VX_STAR),
                  xytext=(0.5745, 2.0335), fontsize=ANN_FS, color="#1A1A1A",
                  fontweight=BOLD, ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color="#1A1A1A", lw=0.9))

    nh = arr(dec["n_hat_energy_normal"])
    th = arr(dec["t_hat_energy_tangent"])
    org = np.array([0.6030, 1.9400])
    sc = np.array([0.0105, 0.0150])
    for vec, c, lab in (
        (nh, C_CORAL, r"$\hat{\mathbf{n}}$ ($\Delta k$ channel)"),
        (th, C_SKY, r"$\hat{\mathbf{t}}$ ($\alpha$ channel)"),
    ):
        v = vec / np.linalg.norm(vec)
        ax_c.annotate("", xy=(org[0] + v[0] * sc[0], org[1] + v[1] * sc[1]),
                      xytext=tuple(org),
                      arrowprops=dict(arrowstyle="-|>", color=c, lw=2.1,
                                      mutation_scale=12), zorder=11)
        ax_c.text(org[0] + v[0] * sc[0] * 1.25, org[1] + v[1] * sc[1] * 1.25,
                  lab, fontsize=ANN_FS, color=c, fontweight=BOLD, ha="left",
                  va="center")
    ax_c.text(0.015, 0.025,
              rf"$\mathbf{{b}}_\alpha$ energy-normal component "
              rf"${sig(dec['b_alpha_normal_component'])}$ (conservative input)" "\n"
              rf"$\mathbf{{b}}_{{\Delta k}}$ normal share "
              rf"${pct(dec['b_dk_normal_ratio'])}$ (work input); column cosine "
              rf"${sig(dec['cos_angle_between_columns'])}$" "\n"
              rf"$\mathrm{{rank}}\,\mathcal{{C}}="
              rf"{E8['actuated_model']['ctrb_rank']}$ (fully controllable): "
              r"$\alpha$ sets speed split, $\Delta k$ sets energy",
              transform=ax_c.transAxes, fontsize=6.7, ha="left", va="bottom",
              color=C_SLATE, bbox=soft_box())
    ax_c.set_xlabel(r"Apex height $y_a$ (m)")
    ax_c.set_ylabel(r"Horizontal speed $v_x$ (m/s)")
    ax_c.set_xlim(0.5715, 0.6585)
    ax_c.set_ylim(1.872, 2.0745)
    ax_c.legend(loc="upper center", fontsize=6.8, ncol=2, frameon=False,
                bbox_to_anchor=(0.50, -0.165))

    # ---------------- (d) Monte Carlo on random rough terrain ----------------
    ax_d.set_title(rf"(d) Random rough terrain: {mc['n_trials']}-trial Monte Carlo",
                   fontsize=SUB_FS)
    mp, ma = mc["passive_1input"], mc["actuated_2input"]
    metrics = [
        ("Success rate\n(%)", mp["success_rate"] * 100, ma["success_rate"] * 100),
        ("Mean height\nRMSE (cm)", mp["height_rmse_mean_m"] * 100,
         ma["height_rmse_mean_m"] * 100),
        ("Mean speed\nRMSE (cm/s)", mp["velocity_rmse_mean_m_s"] * 100,
         ma["velocity_rmse_mean_m_s"] * 100),
        ("Mean max. energy\ndrift (J)", mp["max_energy_drift_mean_J"],
         ma["max_energy_drift_mean_J"]),
    ]
    xg = np.arange(len(metrics))
    w = 0.33
    pv = [m[1] for m in metrics]
    av = [m[2] for m in metrics]
    b1 = ax_d.bar(xg - w / 2, pv, width=w, color=C_GREY, edgecolor="white",
                  linewidth=0.8, zorder=3, label=LBL_PAS)
    b2 = ax_d.bar(xg + w / 2, av, width=w, color=C_CORAL, edgecolor="white",
                  linewidth=0.8, zorder=3, hatch="//", label=LBL_ACT)
    for b, v in zip(b1, pv):
        ax_d.text(b.get_x() + b.get_width() / 2, v * 1.06, rf"${sig(v)}$", fontsize=6.9,
                  ha="center", va="bottom", color=C_GREY, fontweight=BOLD)
    for b, v, p in zip(b2, av, pv):
        rel = (v / p - 1) if p else 0.0
        ax_d.text(b.get_x() + b.get_width() / 2, v * 1.06,
                  rf"${sig(v)}$" "\n" rf"(${pct(rel, signed=True)}$)", fontsize=6.9,
                  ha="center", va="bottom", color=C_CORAL, fontweight=BOLD)
    ax_d.set_yscale("log")
    ax_d.set_ylim(1.0, 3000)
    log_ax(ax_d)
    ax_d.set_xticks(xg)
    ax_d.set_xticklabels([m[0] for m in metrics], fontsize=7.6)
    ax_d.set_ylabel("Metric value (units on x-axis)")
    terr = e2["terrain_distribution"]
    mt = re.search(r"U\[\s*([+-]?[\d.]+)\s*,\s*([+-]?[\d.]+)\s*\]", terr)
    t_lo, t_hi = (float(mt.group(1)), float(mt.group(2))) if mt else (np.nan, np.nan)
    ax_d.text(0.5, 0.975,
              rf"Success ${sig(mp['success_rate']*100)}\%\rightarrow{sig(ma['success_rate']*100)}\%$"
              rf" ({mp['n_success']}/{mc['n_trials']}$\rightarrow${ma['n_success']}/{mc['n_trials']}); "
              rf"height RMSE ${pct(ma['height_rmse_mean_m']/mp['height_rmse_mean_m']-1, signed=True)}$"
              "\n"
              rf"Terrain $\Delta y_g\sim U[{sig(t_lo, 1, True)},\,{sig(t_hi, 1, True)}]$ m i.i.d.; "
              rf"$|\Delta k|\leq{sig(E8['lqr_2d_design']['dk_limit_N_per_m'])}$ N/m",
              transform=ax_d.transAxes, fontsize=6.8, ha="center", va="top",
              color=C_SLATE, bbox=soft_box())
    ax_d.legend(loc="upper right", fontsize=7.0, bbox_to_anchor=(1.0, 0.84))

    save(fig, "fig09_terrain_step_active_energy_L3_3")


# ============================================================================
# Figure 10 - CARE/ZOH deployment vs exact discrete DARE
# ============================================================================
def fig10() -> None:
    rows = E9["rows"]
    crit = E9["critical_sampling_period"]
    rep = E9["representative_responses"]
    Ts_c = crit["Ts_crit_s"]

    Ts = arr([r["Ts"] for r in rows])
    rc = arr([r["rho_care_zoh_deploy"] for r in rows])
    rd = arr([r["rho_dare_exact"] for r in rows])
    deg = np.array([np.nan if r["relative_cost_degradation"] is None
                    else r["relative_cost_degradation"] for r in rows], dtype=float)

    fig = plt.figure(figsize=(13.2, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.04, 0.92, 1.04])
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))

    # ---------------- (a) spectral radius vs Ts ----------------
    ax_a.set_title(r"(a) Closed-loop spectral radius vs. sampling period $T_s$",
                   fontsize=SUB_FS)
    ax_a.axvspan(Ts_c, Ts[-1] * 1.03, color=C_RED, alpha=0.09, zorder=0)
    ax_a.semilogy(Ts, rc, "-o", color=C_CORAL, lw=2.1, ms=4.2, mfc="white", mew=0.9,
                  label=r"CARE/ZOH deployment $\rho(A_d-B_dK_c)$")
    ax_a.semilogy(Ts, rd, "-s", color=C_DEEP, lw=2.1, ms=4.2, mfc="white", mew=0.9,
                  label=r"Exact discrete DARE $\rho(A_d-B_dK_d)$")
    ax_a.axhline(1.0, color=C_RED, lw=1.8)
    ax_a.axvline(Ts_c, color="#1A1A1A", lw=1.3, ls=(0, (3, 2)))
    ax_a.plot([Ts_c], [1.0], marker="*", ms=15, mfc=C_GOLD, mec="#1A1A1A", mew=0.9,
              zorder=10)
    ax_a.annotate("Critical sampling period\n"
                  rf"$T_{{s,\mathrm{{crit}}}}={sig(Ts_c)}$ s "
                  rf"($\rho={sig(crit['rho_at_Ts_crit'])}$)",
                  xy=(Ts_c, 1.0), xytext=(0.62, 0.53), textcoords=ax_a.transAxes,
                  fontsize=ANN_FS,
                  color="#1A1A1A", fontweight=BOLD, ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", color="#1A1A1A", lw=1.0),
                  bbox=soft_box())
    ax_a.text(Ts[-1], 1.14, r"$\rho=1$: divergent above", fontsize=ANN_FS,
              color=C_RED, ha="right", va="bottom", fontweight=BOLD)
    ax_a.set_xlabel(r"Sampling period $T_s$ (s)")
    ax_a.set_ylabel(r"Closed-loop spectral radius $\rho$")
    ax_a.set_xlim(0, Ts[-1] * 1.03)
    ax_a.set_ylim(0.04, 200)
    log_ax(ax_a)
    i_last_stable = int(np.max(np.nonzero(rc <= 1.0)[0]))
    ax_a.text(0.985, 0.025,
              rf"CARE/ZOH: $\rho={sig(rc[i_last_stable])}<1$ up to $T_s={sig(Ts[i_last_stable])}$ s;"
              "\n"
              rf"$\rho={sig(rc[-1])}$ at $T_s={sig(Ts[-1])}$ s" "\n"
              rf"DARE: $\rho\in[{sig(rd.min())},\ {sig(rd.max())}]$ "
              rf"on all {len(rows)} $T_s$ (stable)",
              transform=ax_a.transAxes, fontsize=6.8, ha="right", va="bottom",
              color=C_SLATE, bbox=soft_box())
    ax_a.legend(loc="upper left", fontsize=7.0, bbox_to_anchor=(0.0, 1.005))

    # ---------------- (b) pole migration in the z-plane ----------------
    ax_b.set_title(r"(b) Closed-loop pole migration in the $z$-plane", fontsize=SUB_FS)
    ax_b.set_aspect("equal", adjustable="box")
    th = np.linspace(0, 2 * np.pi, 400)
    ax_b.plot(np.cos(th), np.sin(th), color=C_RED, lw=1.8, zorder=6)
    ax_b.add_patch(patches.Circle((0, 0), 1.0, facecolor=C_TEAL, alpha=0.07,
                                  edgecolor="none", zorder=0))
    ax_b.axhline(0.0, color="#999999", lw=0.8)
    ax_b.axvline(0.0, color="#999999", lw=0.8)

    def poles(key):
        out = []
        for r in rows:
            for p in r[key]:
                out.append((r["Ts"], p["re"], p["im"]))
        return np.array(out)

    pc, pd = poles("poles_care_zoh_deploy"), poles("poles_dare_exact")
    s1 = ax_b.scatter(pd[:, 1], pd[:, 2], c=pd[:, 0], cmap="viridis", s=20,
                      marker="s", edgecolors="white", linewidths=0.45, zorder=7,
                      label=r"Exact DARE (always $|z|<1$)")
    ax_b.scatter(pc[:, 1], pc[:, 2], c=pc[:, 0], cmap="viridis", s=26, marker="o",
                 edgecolors="#B03A2E", linewidths=0.55, zorder=8,
                 label=r"CARE/ZOH (exits for $T_s>T_{s,\mathrm{crit}}$)")
    cb = fig.colorbar(s1, ax=ax_b, pad=0.015, aspect=22)
    cb.set_label(r"$T_s$ (s)", fontsize=8.6)
    cb.ax.tick_params(labelsize=7.6)

    n_out = int(np.sum(np.abs(pc[:, 1] + 1j * pc[:, 2]) > 1.0))
    neg_out = pc[(pc[:, 1] < -1.05) & (pc[:, 1] > -2.4)]
    target_x = float(neg_out[len(neg_out) // 2, 1]) if len(neg_out) else -1.5
    ax_b.annotate(rf"CARE/ZOH poles exit along the" "\n"
                  rf"negative real axis for $T_s>{sig(Ts_c)}$ s" "\n"
                  rf"({n_out} poles; oscillatory divergence)",
                  xy=(target_x, 0.0),
                  xytext=(0.2, 1.72), fontsize=ANN_FS, color=C_RED,
                  fontweight=BOLD, ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
                  bbox=soft_box(alpha=0.95))
    ax_b.text(-2.75, -2.15, r"Unit circle $|z|=1$", fontsize=ANN_FS, color=C_RED,
              ha="left", va="bottom", fontweight=BOLD)
    ax_b.set_xlabel(r"$\mathrm{Re}\,z$")
    ax_b.set_ylabel(r"$\mathrm{Im}\,z$")
    ax_b.set_xlim(-2.85, 3.35)
    ax_b.set_ylim(-2.3, 2.45)
    ax_b.legend(loc="lower right", fontsize=6.6, bbox_to_anchor=(1.0, 0.0))

    # ---------------- (c) representative time responses ----------------
    ax_c.set_title(r"(c) Time responses at representative $T_s$", fontsize=SUB_FS)
    keys = [k for k in rep if k.startswith("Ts_")]
    stable_keys = sorted((k for k in keys if rep[k]["Ts"] < Ts_c), key=lambda k: rep[k]["Ts"])
    unstable_keys = sorted((k for k in keys if rep[k]["Ts"] > Ts_c), key=lambda k: rep[k]["Ts"])
    pick_keys = [stable_keys[0], unstable_keys[0]]
    styles = {pick_keys[0]: ("-", 2.1), pick_keys[1]: ((0, (4, 2)), 1.9)}
    for k in pick_keys:
        node = rep[k]
        Tsv = node["Ts"]
        ls, lw = styles[k]
        for sub, c, nm in (("care_zoh_deploy", C_CORAL, "CARE/ZOH"),
                           ("dare_exact", C_DEEP, "DARE")):
            s = node[sub]
            t, xp = arr(s["t"]), np.abs(arr(s["x_pos"]))
            ax_c.semilogy(t, np.maximum(xp, 1e-10), ls=ls, color=c, lw=lw,
                          label=rf"{nm}, $T_s={sig(Tsv)}$ s ($\rho={sig(s['rho'])}$)")
    x0 = abs(E9["setup"]["x0"][0])
    ax_c.axhline(x0, color=C_GREY, lw=1.0, ls=(0, (4, 2.4)))
    T_sim = E9["setup"]["T_sim_s"]
    ax_c.text(T_sim, x0 * 1.6, rf"Initial $|x_0|={sig(x0)}$ m", fontsize=ANN_FS,
              color=C_GREY, ha="right", va="bottom")
    ax_c.set_xlabel(r"Time $t$ (s)")
    ax_c.set_ylabel(r"$|x_{\mathrm{pos}}(t)|$ (m)")
    ax_c.set_xlim(0, T_sim + 0.05)
    ax_c.set_ylim(1e-10, 1e12)
    ax_c.set_yticks([1e-9, 1e-6, 1e-3, 1e0, 1e3, 1e6, 1e9])
    log_ax(ax_c)
    fin = np.isfinite(deg) & (Ts < Ts_c)
    i_deg = int(np.nonzero(fin)[0][np.argmax(deg[fin])])
    ku = pick_keys[1]
    ax_c.text(0.985, 0.025,
              rf"$T_s={sig(Ts[i_deg])}$ s (stable): CARE/ZOH cost "
              rf"${pct(deg[i_deg], signed=True)}$" "\n"
              rf"$T_s={sig(rep[ku]['Ts'])}$ s: CARE/ZOH diverges "
              rf"($\rho={sig(rep[ku]['care_zoh_deploy']['rho'])}$)," "\n"
              rf"peak ${sig(rep[ku]['care_zoh_deploy']['max_abs_state'])}$; "
              rf"DARE peak ${sig(rep[ku]['dare_exact']['max_abs_state'])}$",
              transform=ax_c.transAxes, fontsize=6.7, ha="right", va="bottom",
              color=C_SLATE, bbox=soft_box())
    ax_c.legend(loc="upper left", fontsize=6.6, ncol=1, bbox_to_anchor=(0.0, 1.0))

    save(fig, "fig10_minicase_a_care_vs_dare")


# ============================================================================
# Entry point
# ============================================================================
FIGURES = [
    ("Fig. 1  SLIP schematic and nominal orbit", fig01),
    ("Fig. 2  Linearization and passive stability", fig02),
    ("Fig. 3  Three-track verification and Riccati convergence", fig03),
    ("Fig. 4  Extreme-weight degeneration", fig04),
    ("Fig. 5  Sampling time and Gramian", fig05),
    ("Fig. 6  Nonlinear closed loop and model mismatch", fig06),
    ("Fig. 7  Friction cone and ADFC-MPC", fig07),
    ("Fig. 8  Constrained LQR vs. MPC", fig08),
    ("Fig. 9  Terrain step and active energy modulation", fig09),
    ("Fig. 10 CARE vs. DARE", fig10),
]
BASENAMES = [
    "fig01_slip_schematic_and_orbit",
    "fig02_linearization_and_passive_stability",
    "fig03_dual_track_and_riccati_convergence",
    "fig04_extreme_parameter_degeneration",
    "fig05_sampling_time_gramian_L3_1",
    "fig06_nonlinear_slip_closed_loop_and_L2a",
    "fig07_friction_cone_adfc_mpc_L2b",
    "fig08_constrained_lqr_vs_mpc_L3_2",
    "fig09_terrain_step_active_energy_L3_3",
    "fig10_minicase_a_care_vs_dare",
]


def main() -> int:
    print("=" * 78)
    print(f"Data   : {DATA_PATH}")
    print(f"Output : {FIG_DIR}")
    print(f"Fonts  : {plt.rcParams['font.sans-serif']}  (pdf.fonttype=42)")
    print("=" * 78)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for title, fn in FIGURES:
            print(f"\n>>> {title}")
            fn()

    all_warn = [f"{w.category.__name__}: {w.message}" for w in caught] + _LOG_WARNINGS

    print("\n" + "=" * 78)
    print("Rendered-text audit")
    print("-" * 78)
    audit_ok = True
    for name, iss in AUDIT.items():
        bad = []
        if iss["cjk"]:
            bad.append(f"CJK x{len(iss['cjk'])}")
        if iss["meta"]:
            bad.append(f"meta x{len(iss['meta'])}: {iss['meta'][:3]}")
        if iss["suptitle"]:
            bad.append("suptitle")
        if iss["overlap"]:
            bad.append(f"overlap x{len(iss['overlap'])}")
        if iss["outside"]:
            bad.append(f"outside x{len(iss['outside'])}")
        status = "ok  " if not bad else "FAIL"
        audit_ok &= not bad
        print(f"  [{status}] {name:<46s} {'; '.join(bad)}")
        for o in iss["overlap"][:12]:
            print(f"           overlap: {o}")
        for o in iss["outside"][:6]:
            print(f"           outside: {o}")

    print("\nWarnings: " + ("none" if not all_warn else f"{len(all_warn)}"))
    for w in all_warn[:20]:
        print(f"  - {w}")

    print("\n" + "=" * 78)
    print("figures_en/ deliverables")
    print("-" * 78)
    files = [FIG_DIR / f"{b}.{ext}" for b in BASENAMES for ext in ("pdf", "png")]
    missing = [f.name for f in files if not f.exists()]
    for f in files:
        if f.exists():
            print(f"  {f.name:<50s} {f.stat().st_size/1024:10.1f} KB")
    print("-" * 78)
    ok = (not missing and not all_warn and audit_ok
          and all(f.stat().st_size > 4096 for f in files if f.exists()))
    if missing:
        print(f"  missing: {missing}")
    print("Result: " + ("ALL CHECKS PASSED" if ok else "CHECKS FAILED"))
    print("=" * 78)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
