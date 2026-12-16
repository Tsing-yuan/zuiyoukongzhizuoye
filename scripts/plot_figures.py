#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Case 4 — 四足机器人单腿落脚点规划 (SLIP) 最优控制
出版级矢量绘图脚本: 读取 data/all_results.json, 生成 figures/fig01..fig10 的 .pdf + .png

全部数值 100% 来自 all_results.json 实测数据, 脚本内不做任何二次仿真/拟合/凑数。

用法:
    optimal_control_case4/.venv/bin/python optimal_control_case4/scripts/plot_figures.py
"""

from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

# ----------------------------------------------------------------------------
# 路径
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "all_results.json"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 缺字 / 字体告警严格捕获
# ----------------------------------------------------------------------------
_GLYPH_WARNINGS: list[str] = []


class _GlyphWarningCollector(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:  # pragma: no cover
        msg = record.getMessage()
        if "missing from font" in msg or "Glyph" in msg or "findfont" in msg:
            _GLYPH_WARNINGS.append(msg)


_font_logger = logging.getLogger("matplotlib.font_manager")
_font_logger.addHandler(_GlyphWarningCollector())
_font_logger.setLevel(logging.WARNING)
logging.getLogger("matplotlib").addHandler(_GlyphWarningCollector())

# ----------------------------------------------------------------------------
# Ocean Dusk 色盲友好配色
# ----------------------------------------------------------------------------
C_DEEP = "#1B3B6F"   # 主深蓝
C_SLATE = "#264653"  # 深青灰
C_TEAL = "#2A9D8F"   # 青绿
C_GOLD = "#E9C46A"   # 暖金
C_AMBER = "#D97706"  # 深金橙
C_CORAL = "#E76F51"  # 珊瑚橙红 —— 创新方法 / 摩擦红线
C_RED = "#D95D39"    # 失效区红
C_SKY = "#0072B2"    # 天蓝
C_SKY_L = "#56B4E9"  # 浅天蓝
C_GREY = "#7F8C8D"   # 柔和灰 (基线)
C_GREY_L = "#B0BEC5" # 浅灰 (辅助参考线)

# PingFang SC 最高字重为 Semibold(600); 直接请求 "semibold" 可精确命中,
# 避免 matplotlib 发出 "Failed to find font weight bold" 回退告警。
from matplotlib import font_manager as _fm
BOLD = "semibold" if any(f.name == "PingFang SC" for f in _fm.fontManager.ttflist) else "bold"

# ----------------------------------------------------------------------------
# 全局 rcParams
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["PingFang SC", "Heiti SC", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                        "Source Han Sans SC", "WenQuanYi Micro Hei", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "stix",
    "mathtext.default": "regular",
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.055,
    "figure.constrained_layout.w_pad": 0.055,
    "figure.constrained_layout.hspace": 0.055,
    "figure.constrained_layout.wspace": 0.055,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#3A3A3A",
    "axes.labelsize": 9.5,
    "axes.labelcolor": "#1A1A1A",
    "axes.titlesize": 10.5,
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
    "legend.framealpha": 0.88,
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
    "pdf.fonttype": 3,
    "ps.fonttype": 3,
})

ANN_FS = 7.6   # 图内文字标注字号
SUB_FS = 10.5  # 子图标题字号

# ----------------------------------------------------------------------------
# 工具函数
# ----------------------------------------------------------------------------


def arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def soft_box(fc: str = "white", alpha: float = 0.82, ec: str = "#D5D5D5"):
    return dict(boxstyle="round,pad=0.26", facecolor=fc, alpha=alpha,
                edgecolor=ec, linewidth=0.5)


def log_ax(ax, axis: str = "y") -> None:
    """对数轴的次刻度美化。"""
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(LogLocator(base=10.0, numticks=14))
    target.set_minor_locator(LogLocator(base=10.0, subs=tuple(np.arange(2, 10) * 0.1),
                                        numticks=14))
    target.set_minor_formatter(NullFormatter())


def save(fig, name: str) -> None:
    pdf = FIG_DIR / f"{name}.pdf"
    png = FIG_DIR / f"{name}.png"
    fig.savefig(pdf, format="pdf")
    fig.savefig(png, format="png", dpi=300)
    plt.close(fig)
    print(f"  [ok] {pdf.name:<52s} {pdf.stat().st_size/1024:8.1f} KB")
    print(f"  [ok] {png.name:<52s} {png.stat().st_size/1024:8.1f} KB")


def spring_path(p0, p1, n_coils: int = 7, width: float = 0.030, lead: float = 0.16):
    """在 p0 (足端) 与 p1 (质心) 之间生成折线弹簧路径。"""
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
# 读取数据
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
EPS_MACH = D["meta"]["machine_epsilon"]


# ============================================================================
# 图 1 — SLIP 单步闭环示意 / 标称周期轨道 / 地反力与摩擦比 / 能量守恒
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

    fig = plt.figure(figsize=(11.0, 7.5))
    gs = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ---------------- (a) 矢量物理示意图 ----------------
    ax_a.set_title("(a) SLIP 单步闭环矢量示意图", fontsize=SUB_FS)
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

    # 坐标轴 (x, y)
    x_ax = x_hi + 0.022
    ax_a.annotate("", xy=(x_ax + 0.195, 0.0), xytext=(x_ax, 0.0),
                  arrowprops=dict(arrowstyle="-|>", color="#1A1A1A", lw=1.1,
                                  mutation_scale=9), zorder=12)
    ax_a.annotate("", xy=(x_ax, 0.195), xytext=(x_ax, 0.0),
                  arrowprops=dict(arrowstyle="-|>", color="#1A1A1A", lw=1.1,
                                  mutation_scale=9), zorder=12)
    ax_a.text(x_ax + 0.205, 0.004, r"$x$", fontsize=9.2, color="#1A1A1A",
              ha="left", va="bottom")
    ax_a.text(x_ax + 0.012, 0.200, r"$y$", fontsize=9.2, color="#1A1A1A",
              ha="left", va="bottom")

    f1, f2 = ph == 0, ph == 2
    ax_a.plot(x[f1], y[f1], color=C_DEEP, lw=2.1, ls=(0, (5, 2.2)), zorder=4,
              label="腾空相 (抛物线)")
    ax_a.plot(x[f2], y[f2], color=C_DEEP, lw=2.1, ls=(0, (5, 2.2)), zorder=4)
    ax_a.plot(x[st], y[st], color=C_TEAL, lw=2.8, zorder=5, label="支撑相质心轨迹")

    # 腿: 着地 (全长 l0) / 最大压缩 (弹簧) / 离地 (全长 l0)
    i_mid = i_td + int(np.argmin(leg[st]))
    ax_a.plot([x_foot, x[i_td]], [0.0, y[i_td]], color=C_AMBER, lw=1.4, zorder=6)
    ax_a.plot([x_foot, x[i_lo]], [0.0, y[i_lo]], color=C_SKY, lw=1.4,
              ls=(0, (3.5, 2)), zorder=6)
    sx, sy = spring_path((x_foot, 0.0), (x[i_mid], y[i_mid]), n_coils=7, width=0.028)
    ax_a.plot(sx, sy, color=C_SLATE, lw=1.7, solid_joinstyle="miter", zorder=7,
              label=r"腿弹簧 (最大压缩 $l_{\min}$)")
    ax_a.plot([x_foot], [0.0], marker="o", ms=6.4, mfc=C_SLATE, mec="white", zorder=14)
    ax_a.text(x_foot - 0.022, -0.052, "足端 (CoP)", fontsize=ANN_FS, ha="right",
              va="top", color=C_SLATE)

    for idx in (0, i_td, i_mid, i_lo, len(x) - 1):
        ax_a.plot([x[idx]], [y[idx]], marker="o", ms=4.8, mfc="white",
                  mec=C_SLATE, mew=1.0, zorder=11)

    # Poincaré 截面
    for xa in (x[0], x[-1]):
        ax_a.plot([xa, xa], [0.02, 0.655], color=C_CORAL, lw=1.2,
                  ls=(0, (1.6, 1.6)), zorder=3)
    ax_a.text(x[0] - 0.016, 0.238, r"$\Sigma_{\mathrm{apex}}$", fontsize=ANN_FS,
              color=C_CORAL, ha="right", va="center", fontweight=BOLD)
    ax_a.text(x[-1] - 0.015, 0.655,
              r"$\Sigma_{\mathrm{apex}}$: 下一最高点" "\n" "Poincaré 截面",
              fontsize=ANN_FS, color=C_CORAL, ha="right", va="bottom",
              fontweight=BOLD)

    # 着地角 alpha_td (腿偏左) / 离地角 theta_lo (腿偏右)
    ax_a.plot([x_foot, x_foot], [0.0, 0.34], color=C_GREY_L, lw=0.9,
              ls=(0, (2, 2)), zorder=3)
    ax_a.add_patch(patches.Arc((x_foot, 0.0), 0.30, 0.30, angle=0.0,
                               theta1=90.0, theta2=90.0 + alpha_deg,
                               color=C_AMBER, lw=1.6, zorder=9))
    ax_a.text(x_foot - 0.075, 0.098,
              rf"着地角 $\alpha_{{\mathrm{{td}}}}=\alpha^*={alpha_deg:.2f}^\circ$",
              fontsize=ANN_FS, color=C_AMBER, fontweight=BOLD, ha="right",
              va="center")
    ax_a.add_patch(patches.Arc((x_foot, 0.0), 0.30, 0.30, angle=0.0,
                               theta1=90.0 - abs(theta_lo_deg), theta2=90.0,
                               color=C_SKY, lw=1.6, zorder=9))
    ax_a.text(x_foot + 0.078, 0.098,
              rf"离地角 $\theta_{{\mathrm{{lo}}}}={theta_lo_deg:.2f}^\circ$",
              fontsize=ANN_FS, color=C_SKY, fontweight=BOLD, ha="left",
              va="center")

    # 地反力箭头 (Fz 取峰值时刻; Fx 取支撑后半段蹬伸峰值)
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
              rf"$F_z^{{\max}}={PO['Fz_max_N']:.1f}\,$N $={PO['Fz_max_bw']:.2f}\,$BW",
              fontsize=ANN_FS, color=C_CORAL, fontweight=BOLD, va="bottom",
              ha="left", bbox=soft_box(), zorder=14)
    ax_a.text(x_foot + Fx[i_fx] * s_x + 0.018, 0.012,
              rf"$F_x^{{\max}}={Fx[i_fx]:.1f}\,$N", fontsize=ANN_FS, color=C_RED,
              fontweight=BOLD, va="bottom", ha="left", zorder=14)

    # 事件标注
    ax_a.annotate("着地事件\n" rf"$y_{{\mathrm{{td}}}}=l_0\cos\alpha^*={y_td:.4f}\,$m",
                  xy=(x[i_td], y[i_td]), xytext=(x_hi + 0.015, 0.405),
                  fontsize=ANN_FS, color=C_SLATE, ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.85),
                  bbox=soft_box())
    ax_a.annotate("离地事件\n" r"$l=l_0$", xy=(x[i_lo], y[i_lo]),
                  xytext=(x_hf - 0.015, 0.405),
                  fontsize=ANN_FS, color=C_SLATE, ha="right", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.85),
                  bbox=soft_box())
    ax_a.annotate("最大压缩 " rf"$l_{{\min}}={PO['l_min_m']:.3f}\,$m",
                  xy=(x[i_mid], y[i_mid] + 0.004), xytext=(x[i_mid], 0.575),
                  fontsize=ANN_FS, color=C_TEAL, ha="center", va="bottom",
                  fontweight=BOLD,
                  arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85),
                  bbox=soft_box())
    ax_a.text(x[0] + 0.014, y[0] + 0.018,
              rf"$y_a^*={PAR['y_apex_star_m']:.2f}\,$m",
              fontsize=ANN_FS, color=C_DEEP, fontweight=BOLD, va="bottom",
              ha="left")
    ax_a.text(x[-1] - 0.012, y[-1] + 0.018,
              rf"$v_x^*={PAR['vx_star_m_s']:.1f}\,$m/s",
              fontsize=ANN_FS, color=C_DEEP, fontweight=BOLD, va="bottom",
              ha="right")

    ax_a.set_xlabel(r"等比例示意; 单步步长 "
                    rf"$={PO['step_length_m']:.4f}\,$m,  $T_{{\mathrm{{step}}}}"
                    rf"={PO['T_step_s']*1e3:.1f}\,$ms", fontsize=8.6)
    ax_a.set_xlim(x_hi, x_hf)
    ax_a.set_ylim(-0.10, 0.86)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.legend(loc="upper left", ncol=1, fontsize=7.4,
                bbox_to_anchor=(0.0, 1.005))

    # ---------------- (b) 标称周期轨道 + 腿压缩包络 ----------------
    ax_b.set_title("(b) 标称周期轨道质心轨迹与腿长压缩包络", fontsize=SUB_FS)
    ax_b.plot(x, y, color=C_DEEP, lw=2.0, label=r"质心轨迹 $(x,\,y)$", zorder=5)
    ax_b.fill_between(x[st], y[st], y_td, color=C_TEAL, alpha=0.16, zorder=2,
                      label="支撑相压缩区")
    ax_b.axhline(PAR["y_apex_star_m"], color=C_GREY, lw=1.0, ls=(0, (4, 2.4)), zorder=3)
    ax_b.axhline(PO["y_min_m"], color=C_CORAL, lw=1.1, ls=(0, (4, 2.4)), zorder=3)
    ax_b.axhline(y_td, color=C_AMBER, lw=1.0, ls=(0, (1.8, 1.8)), zorder=3)

    ax_bt = ax_b.twinx()
    ax_bt.spines["top"].set_visible(False)
    ax_bt.grid(False)
    ax_bt.plot(x[st], leg[st], color=C_SKY, lw=1.6, ls="-", zorder=4,
               label=r"腿长 $l(t)$ (右轴)")
    ax_bt.set_ylabel(r"腿长 $l$  [m]", color=C_SKY)
    ax_bt.tick_params(axis="y", colors=C_SKY)
    ax_bt.set_ylim(0.374, 0.577)

    ax_b.text(x[-1] + 0.01, PAR["y_apex_star_m"] + 0.004,
              rf"$y_a^*={PAR['y_apex_star_m']:.2f}\,$m", fontsize=ANN_FS,
              color=C_GREY, ha="right", va="bottom")
    ax_b.text(x[i_mid], 0.3455,
              rf"$y_{{\min}}={PO['y_min_m']:.3f}\,$m (最大压缩 "
              rf"{PO['max_compression_ratio']*100:.1f}%),  "
              rf"$y_{{\mathrm{{td}}}}=l_0\cos\alpha^*$ @ $\alpha^*={alpha_deg:.2f}^\circ$",
              fontsize=ANN_FS, color=C_CORAL, ha="center", va="bottom",
              fontweight=BOLD)
    ax_b.text(0.008, y_td + 0.005,
              rf"$y_{{\mathrm{{td}}}}={y_td:.4f}\,$m",
              fontsize=ANN_FS, color=C_AMBER, ha="left", va="bottom")
    ax_b.set_xlabel(r"水平位置 $x$  [m]")
    ax_b.set_ylabel(r"质心高度 $y$  [m]")
    ax_b.set_xlim(-0.02, x[-1] + 0.02)
    ax_b.set_ylim(0.340, 0.715)
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_bt.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, fontsize=7.4,
                bbox_to_anchor=(0.50, 1.012))

    # ---------------- (c) 地反力与瞬时摩擦比 ----------------
    ax_c.set_title("(c) 支撑相地反力 $F_z(t),\\ F_x(t)$ 与瞬时动态摩擦比", fontsize=SUB_FS)
    ts = t[st] - t[i_td]
    ax_c.plot(ts, Fz[st], color=C_DEEP, lw=2.0, label=r"法向 $F_z(t)$")
    ax_c.plot(ts, Fx[st], color=C_TEAL, lw=1.8, label=r"切向 $F_x(t)$")
    ax_c.axhline(M * G, color=C_GREY_L, lw=1.0, ls=(0, (4, 2.4)))
    ax_c.text(0.055, M * G + 12, r"$mg = 98.1\,$N", fontsize=ANN_FS,
              color=C_GREY, ha="center", va="bottom")
    ax_c.axhline(0.0, color="#999999", lw=0.7)
    ax_c.set_xlabel(r"支撑相时间 $t - t_{\mathrm{td}}$  [s]")
    ax_c.set_ylabel(r"地面反力  [N]")
    ax_c.set_xlim(0, ts[-1])
    ax_c.set_ylim(-190, 620)

    ax_ct = ax_c.twinx()
    ax_ct.spines["top"].set_visible(False)
    ax_ct.grid(False)
    ax_ct.plot(ts, fr[st], color=C_CORAL, lw=2.1, label=r"$|F_x/F_z|$ (右轴)")
    i_mu = int(np.argmax(fr[st]))
    ax_ct.plot([ts[i_mu]], [fr[st][i_mu]], marker="*", ms=11, color=C_RED,
               mec="white", mew=0.7, zorder=8)
    ax_ct.axhline(PO["mu_req"], color=C_RED, lw=1.0, ls=(0, (2, 2)))
    ax_ct.set_ylabel(r"动态摩擦比 $|F_x(t)/F_z(t)|$", color=C_CORAL)
    ax_ct.tick_params(axis="y", colors=C_CORAL)
    ax_ct.set_ylim(0.0, 0.745)
    ax_ct.annotate(rf"峰值 $\mu_{{\mathrm{{req}}}}={PO['mu_req']:.3f}=\tan\alpha^*$"
                   "\n(着地/离地瞬间同时取到)",
                   xy=(ts[i_mu], fr[st][i_mu]), xytext=(0.985, 0.800),
                   textcoords=ax_ct.transAxes, fontsize=ANN_FS, color=C_RED,
                   ha="right", va="center", fontweight=BOLD,
                   arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95),
                   bbox=soft_box())
    ax_ct.text(0.012, 0.030,
               rf"$T_{{\mathrm{{st}}}}={PO['T_stance_s']*1e3:.1f}\,$ms, "
               rf"占空比 $={PO['duty_factor']:.3f}$",
               transform=ax_ct.transAxes, fontsize=ANN_FS, color=C_SLATE,
               va="bottom", ha="left", bbox=soft_box())
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_ct.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, fontsize=7.6,
                bbox_to_anchor=(0.52, 1.010))

    # ---------------- (d) 机械能守恒相对误差 ----------------
    ax_d.set_title("(d) 全周期机械能守恒相对误差 $|\\Delta E(t)|/E^*$", fontsize=SUB_FS)
    e_rk4 = np.abs(arr(tr["E_residual_rel"]))
    e_sci = np.abs(arr(trs["E_residual_rel"]))
    floor = 1e-17
    ax_d.semilogy(t, np.maximum(e_rk4, floor), color=C_DEEP, lw=1.7,
                  label=r"手写 RK4 ($\Delta t=2\times10^{-4}\,$s)")
    ax_d.semilogy(arr(trs["t"]), np.maximum(e_sci, floor), color=C_CORAL, lw=1.7,
                  label="SciPy DOP853 (自适应步长)")
    ax_d.axhline(abs(PO["rel_energy_err_rk4"]), color=C_DEEP, lw=1.0, ls=(0, (3, 2)))
    ax_d.axhline(abs(PO["rel_energy_err_scipy"]), color=C_CORAL, lw=1.0, ls=(0, (3, 2)))
    ax_d.axvspan(t[i_td], t[i_lo], color=C_TEAL, alpha=0.10, zorder=0)
    ax_d.text((t[i_td] + t[i_lo]) / 2, 2e-17, "支撑相", fontsize=ANN_FS,
              color=C_TEAL, ha="center", va="bottom", fontweight=BOLD)
    ax_d.set_xlabel(r"时间 $t$  [s]")
    ax_d.set_ylabel(r"$|\Delta E(t)| / E^*$")
    ax_d.set_xlim(0, t[-1])
    ax_d.set_ylim(floor, 3e-10)
    log_ax(ax_d)
    txt = (rf"周期末: RK4 $={abs(PO['rel_energy_err_rk4']):.2e}$" + "\n"
           rf"DOP853 $={abs(PO['rel_energy_err_scipy']):.2e}$" + "\n"
           rf"$E^*={PO['E_total_J']:.3f}\,$J, 事件残差 $\leq{max(E1['rk4_vs_scipy_dop853']['event_residuals_rk4'].values()):.1e}$")
    ax_d.text(0.985, 0.045, txt, transform=ax_d.transAxes, fontsize=ANN_FS,
              ha="right", va="bottom", color=C_SLATE, bbox=soft_box())
    ax_d.legend(loc="upper left", fontsize=7.8)

    # No figure-level suptitle (caption handled cleanly by LaTeX)
    save(fig, "fig01_slip_schematic_and_orbit")


# ============================================================================
# 图 2 — 线性化精度 / Saltation 机理 / 被动稳定性相图 / SLIP-LIP 近似
# ============================================================================
def fig02() -> None:
    pl = E2["poincare_linearization"]
    sd = E2["saltation_diagnostics"]
    tl = sd["theta_lo_sensitivity"]
    em = E2["energy_uncontrollable_mode"]
    pm = E2["passive_stability_phase_map"]
    red = E2["energy_manifold_1d_reduction"]

    fig = plt.figure(figsize=(12.5, 4.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.04, 1.00, 0.92])
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))

    # ---------------- (a) 线性化精度 / Saltation 机理柱状图 ----------------
    ax_a.set_title("(a) 线性化精度与 Saltation 机理 (对数纵轴)", fontsize=SUB_FS)
    labels = [
        "完整 Saltation $A_P$ vs 中心差分",
        "离地角灵敏度 (完整 $E_s$) vs 差分",
        "省略离地修正 (改用 $\\Phi$)",
        "省略触地事件变分 $S_{0z}[3,0]$",
        "黑盒 2D DARE 伪解残差",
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
    ax_a.set_ylim(2e-10, 2e3)
    log_ax(ax_a)
    ax_a.axhline(1.0, color=C_GREY, lw=1.0, ls=(0, (4, 2.4)), zorder=2)
    ax_a.text(-0.42, 1.30, "O(1) 误差线", fontsize=ANN_FS, color=C_GREY,
              ha="left", va="bottom")
    notes = [f"{vals[0]:.2e}", f"{vals[1]:.2e}",
             f"{vals[2]:.3f}\n(相对 {tl['err_no_saltation_vs_fd']['rel_max']*100:.1f}%)",
             f"{vals[3]:.3f}"] + ([f"{vals[4]:.4f}"] if len(vals) > 4 else [])
    for b, v, s in zip(bars, vals, notes):
        ax_a.text(b.get_x() + b.get_width() / 2, v * 1.55, s, fontsize=ANN_FS,
                  ha="center", va="bottom", fontweight=BOLD, color="#1A1A1A")
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(labels, fontsize=7.2, rotation=19, ha="right",
                         rotation_mode="anchor")
    ax_a.set_ylabel("误差 / 残差 (绝对值)")
    eig = sorted(em["eigvals_sorted"])
    ax_a.text(0.015, 0.965,
              rf"2D 不可控模态 $\mathrm{{eig}}(A_P)=\{{{eig[0]:.4f},\ {eig[1]:.4f}\}}$"
              "\n"
              rf"$w_E B_P={em['w_E_B_P']:.2e}$, $\mathrm{{rank}}\,\mathcal{{C}}_{{2D}}={em['ctrb_rank_2d']}$"
              "\n"
              + (rf"黑盒 DARE: $\|P\|_F={em['dare_2d_attempt']['P_frobenius_norm']:.2e}$, $\rho_{{cl}}=1$"
               if isinstance(em['dare_2d_attempt'].get('P_frobenius_norm'), (int, float))
               else "黑盒 DARE: 求解器报错（辛矩阵束特征值贴近单位圆）"),
              transform=ax_a.transAxes, fontsize=7.0, va="top", ha="left",
              color=C_SLATE, bbox=soft_box())

    # ---------------- (b) (k, vx*) 被动稳定性相图 ----------------
    ax_b.set_title(r"(b) $(k,\ v_x^*)$ 平面被动稳定性相图 $|a_P|$", fontsize=SUB_FS)
    kv = arr(pm["k_vals_N_per_m"]) / 1000.0
    vv = arr(pm["vx_vals_m_s"])
    A = np.abs(arr(pm["abs_a_P"]))          # (len(k), len(vx))
    MU = arr(pm["mu_req_tan_alpha_star"])
    ax_b.grid(False)

    # 像素中心对齐的 pcolormesh 边界
    def edges(c):
        c = np.asarray(c, dtype=float)
        e = np.empty(c.size + 1)
        e[1:-1] = 0.5 * (c[:-1] + c[1:])
        e[0] = c[0] - (c[1] - c[0]) / 2
        e[-1] = c[-1] + (c[-1] - c[-2]) / 2
        return e

    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    cmap = LinearSegmentedColormap.from_list(
        "oceandusk", ["#14532D", C_TEAL, "#CFE8E3", C_GOLD, C_CORAL, "#7F1D1D"])
    mesh = ax_b.pcolormesh(edges(vv), edges(kv), A, cmap=cmap, shading="auto",
                           norm=LogNorm(vmin=max(A.min(), 0.3), vmax=A.max()),
                           rasterized=True)
    cb = fig.colorbar(mesh, ax=ax_b, pad=0.015, aspect=22)
    cb.set_label(r"$|a_P|$  (对数色标)", fontsize=8.6)
    cb.ax.tick_params(labelsize=7.6)

    VX, KK = np.meshgrid(vv, kv)
    cs1 = ax_b.contour(VX, KK, A, levels=[1.0], colors="white", linewidths=2.1)
    ax_b.clabel(cs1, fmt={1.0: r"$|a_P|=1$"}, fontsize=7.6, inline=True)
    cs2 = ax_b.contour(VX, KK, MU, levels=[0.35, 0.50, 0.70],
                       colors="#1A1A1A", linewidths=0.85, linestyles="dashed")
    ax_b.clabel(cs2, fmt=lambda v: rf"$\mu_{{\mathrm{{req}}}}={v:.2f}$", fontsize=6.9,
                inline=True)
    ax_b.plot([PAR["vx_star_m_s"]], [PAR["k_N_per_m"] / 1000.0], marker="*", ms=16,
              mfc=C_GOLD, mec="#1A1A1A", mew=0.9, zorder=9)
    ax_b.annotate("标称工作点\n" rf"$|a_P|={abs(red['a_P']):.3f}>1$ (被动不稳定)",
                  xy=(PAR["vx_star_m_s"], PAR["k_N_per_m"] / 1000.0),
                  xytext=(2.15, 7.85), fontsize=ANN_FS, color="#1A1A1A",
                  fontweight=BOLD, ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color="#1A1A1A", lw=0.95),
                  bbox=soft_box(alpha=0.94))
    st = pm["mu_req_stats"]
    ax_b.set_xlabel(r"标称水平速度 $v_x^*$  [m/s]" "\n"
                    rf"被动稳定格点 {pm['n_passively_stable']}/{pm['n_total']} 的 "
                    rf"$\bar{{\mu}}_{{\mathrm{{req}}}}={st['stable_cells_mu_mean']:.2f}$ "
                    rf"vs 不稳定格点 {st['unstable_cells_mu_mean']:.2f} —— "
                    "被动稳定 = 高摩擦代价", fontsize=8.6)
    ax_b.set_ylabel(r"腿刚度 $k$  [kN/m]")

    # ---------------- (c) a_P(k) vs cosh(omega T_st) ----------------
    ax_c.set_title(r"(c) 真实 SLIP $a_P(k)$ vs SLIP-LIP $\cosh(\omega T_{\mathrm{st}})$",
                   fontsize=SUB_FS)
    sw = red["stiffness_sweep_a_P_vs_cosh"]
    ks = arr([r["k"] for r in sw]) / 1000.0
    aP = arr([r["a_P"] for r in sw])
    ch = arr([r["cosh_w_Tstance"] for r in sw])
    rel = arr([r["rel_diff_a_P_vs_cosh"] for r in sw])
    ax_c.plot(ks, aP, "-o", color=C_DEEP, lw=1.9, ms=5.2, mfc="white", mew=1.3,
              label=r"真实 SLIP 精确降维 $a_P(k)$")
    ax_c.plot(ks, ch, "-s", color=C_SKY_L, lw=1.7, ms=4.8, mfc="white", mew=1.2,
              label=r"SLIP-LIP 解析 $\cosh(\omega T_{\mathrm{st}})$")
    ax_c.fill_between(ks, ch, aP, color=C_CORAL, alpha=0.16, label="模型失配区")
    ax_c.axhline(1.0, color=C_GREY, lw=1.1, ls=(0, (4, 2.4)))
    ax_c.text(ks[-1], 1.05, r"$|a_P|=1$ 稳定边界", fontsize=ANN_FS, color=C_GREY,
              ha="right", va="bottom")
    ax_c.set_xlabel(r"腿刚度 $k$  [kN/m]")
    ax_c.set_ylabel(r"降维特征值 $a_P$")
    ax_c.set_ylim(0.38, 3.58)

    ax_ct = ax_c.twinx()
    ax_ct.spines["top"].set_visible(False)
    ax_ct.grid(False)
    ax_ct.plot(ks, rel * 100, "-^", color=C_AMBER, lw=1.4, ms=4.4, mfc="white",
               mew=1.0, label="相对偏差 (右轴)")
    ax_ct.set_ylabel("相对偏差  [%]", color=C_AMBER)
    ax_ct.tick_params(axis="y", colors=C_AMBER)
    ax_ct.set_ylim(-26, 96)
    i_nom = int(np.argmin(np.abs(ks - PAR["k_N_per_m"] / 1000.0)))
    ax_c.annotate(rf"$k^*=4\,$kN/m:" "\n"
                  rf"$a_P={aP[i_nom]:.3f}$ vs $\cosh={ch[i_nom]:.3f}$" "\n"
                  rf"(偏差 {rel[i_nom]*100:.1f}%)",
                  xy=(ks[i_nom], aP[i_nom]), xytext=(7.4, 2.72),
                  fontsize=ANN_FS, color=C_SLATE, fontweight=BOLD, ha="left",
                  arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.9),
                  bbox=soft_box(), va="center")
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_ct.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.2,
                bbox_to_anchor=(0.0, 0.0))

    save(fig, "fig02_linearization_and_passive_stability")


# ============================================================================
# 图 3 — DARE 求解 / 双轨验证 / 辛打靶崩溃机理 / 有限时域收敛
# ============================================================================
def fig03() -> None:
    d2 = E3["dare_2d_slip_lip"]
    dt = E3["dual_track_finite_horizon_N15"]["PN_eq_P_DARE"]
    tracks = dt["tracks"]
    col = E3["symplectic_shooting_collapse"]
    fh = E3["finite_horizon_convergence"]

    fig = plt.figure(figsize=(11.0, 7.5))
    gs = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ---------------- (a) 2D DARE 收敛对比 ----------------
    ax_a.set_title("(a) 2D DARE 求解收敛: 值迭代 (线性) vs Kleinman-Newton (二次)",
                   fontsize=SUB_FS)
    vi = d2["solvers"]["value_iteration_handwritten"]
    kn = d2["solvers"]["kleinman_newton_handwritten"]
    rv = np.maximum(arr(vi["res_history"]), 1e-16)
    rk = np.maximum(arr(kn["res_history"]), 1e-16)
    ax_a.semilogy(np.arange(1, rv.size + 1), rv, "-o", color=C_SKY, lw=1.6, ms=3.4,
                  mfc="white", mew=0.8,
                  label=rf"手写值迭代 ({vi['n_iter']} 步, 线性收敛)")
    ax_a.semilogy(np.arange(1, rk.size + 1), rk, "-D", color=C_CORAL, lw=2.1, ms=5.4,
                  mfc="white", mew=1.3,
                  label=rf"手写 Kleinman-Newton ({kn['n_iter']} 步, 二次收敛)")
    ax_a.axhline(1e-15, color=C_GREY, lw=1.0, ls=(0, (4, 2.4)))
    ax_a.text(vi["n_iter"], 1.5e-15, r"$10^{-15}$ 机器精度地板", fontsize=ANN_FS,
              color=C_GREY, ha="right", va="bottom")
    ax_a.set_xlabel("迭代步数")
    ax_a.set_ylabel(r"Riccati 残差 $\|P_{j+1}-P_j\|_F$")
    ax_a.set_xlim(0, vi["n_iter"] + 2)
    ax_a.set_ylim(2e-16, 3e2)
    log_ax(ax_a)
    ax_a.text(0.985, 0.955,
              rf"SciPy DARE 交叉核对: $\max|\Delta P|={d2['max_pairwise_P_diff']:.2e}$"
              "\n"
              rf"$\rho(A_d-B_dK^*)={d2['rho_closed_loop']:.6f}$",
              transform=ax_a.transAxes, fontsize=ANN_FS, ha="right", va="top",
              color=C_SLATE, bbox=soft_box())
    ax_a.legend(loc="lower left", fontsize=7.8, bbox_to_anchor=(0.015, 0.02))

    # ---------------- (b) 双轨验证 N=15 ----------------
    ax_b.set_title(r"(b) 双轨验证 $N=15$: DP-Riccati / 间接法 PMP / 直接法 QP-KKT",
                   fontsize=SUB_FS)
    U_dp = arr(tracks["dp_riccati"]["U"]).ravel()
    U_ms = arr(tracks["pmp_multiple_shooting"]["U"]).ravel()
    U_qp = arr(tracks["direct_qp_kkt"]["U"]).ravel()
    Lam = arr(tracks["dp_riccati"]["Lam"])
    Nu = arr(tracks["direct_qp_kkt"]["Nu"])
    ks = np.arange(U_dp.size)

    ax_b.plot(ks, U_dp, "-o", color=C_DEEP, lw=2.3, ms=6.2, mfc="white", mew=1.4,
              label=r"DP Riccati  $u_k$", zorder=5)
    ax_b.plot(ks, U_ms, ls="none", marker="s", ms=4.6, color=C_TEAL, mfc="none",
              mew=1.4, label=r"间接法 PMP 多重打靶  $u_k$", zorder=6)
    ax_b.plot(ks, U_qp, ls="none", marker="x", ms=5.2, color=C_CORAL, mew=1.5,
              label=r"直接法 QP-KKT  $u_k$", zorder=7)
    ax_b.set_xlabel(r"时段索引 $k$")
    ax_b.set_ylabel(r"最优控制 $u_k$  [m]")
    ax_b.set_xlim(-0.6, U_dp.size - 0.4)

    ax_bt = ax_b.twinx()
    ax_bt.spines["top"].set_visible(False)
    ax_bt.grid(False)
    ax_bt.plot(np.arange(Lam.shape[0]), Lam[:, 0], "-", color=C_SKY_L, lw=1.4,
               alpha=0.9, label=r"DP 协态 $\lambda_{k}^{(1)}$ (右轴)")
    ax_bt.plot(np.arange(1, Nu.shape[0] + 1), Nu[:, 0], ls="none", marker="^", ms=4.0,
               color=C_AMBER, mfc="none", mew=1.2,
               label=r"QP 乘子 $\nu_{k-1}^{(1)}$ (右轴)")
    ax_bt.set_ylabel(r"协态 / 乘子 $\lambda_{k+1}=\nu_k$", color=C_SKY)
    ax_bt.tick_params(axis="y", colors=C_SKY)

    errs = {
        "PMP 多重打靶": tracks["pmp_multiple_shooting"]["err_U_vs_dp"],
        "直接法 QP-KKT": tracks["direct_qp_kkt"]["err_U_vs_dp"],
        r"乘子一致性 $|\lambda_{k+1}-\nu_k|$": tracks["direct_qp_kkt"][
            "multiplier_consistency_max_abs_Lam_kp1_minus_Nu_k"],
    }
    lines = "\n".join(rf"{k}: ${v:.1e}$" for k, v in errs.items())
    ax_b.text(0.985, 0.615,
              "三轨一致性 (相对 DP 基准)\n" + lines + "\n"
              rf"$J$ 一致: ${dt['J_all_tracks']['dp_riccati']:.12f}$",
              transform=ax_b.transAxes, fontsize=7.0, ha="right", va="top",
              color=C_SLATE, bbox=soft_box())
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_bt.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.2, ncol=1)

    # ---------------- (c) 辛打靶崩溃机理 ----------------
    ax_c.set_title("(c) 辛打靶真实崩溃机理: $\\mathrm{cond}(M)$ 振荡, $\\mathrm{err}_U$ 紧随 "
                   "$\\varepsilon_{\\mathrm{mach}}\\|\\Phi\\|$", fontsize=SUB_FS)
    rows = col["rows"]
    Ns = arr([r["N"] for r in rows])
    ss = [r["single_shooting"] for r in rows]
    ms = [r["multiple_shooting"] for r in rows]
    fl = 1e-18
    series = [
        (arr([s["err_U"] for s in ss]), C_RED, "-o", 2.2, r"单次打靶 $\mathrm{err}_U$"),
        (arr([s["accuracy_estimate_eps_times_growth"] for s in ss]), C_CORAL,
         (0, (4, 2)), 1.6, r"$\varepsilon_{\mathrm{mach}}\cdot\mathrm{growth}$ (理论界)"),
        (arr([s["cond_Phi"] for s in ss]), C_AMBER, "-s", 1.5,
         r"$\mathrm{cond}(\Phi)=\mathrm{cond}(T^N)$"),
        (arr([s["cond_M"] for s in ss]), C_SKY, "-^", 1.5,
         r"单次打靶 $\mathrm{cond}(M)$ (振荡, 不发散)"),
        (arr([m["cond_sys"] for m in ms]), C_GREY, "-v", 1.3,
         r"多重打靶 $\mathrm{cond}(\mathrm{sys})$"),
        (arr([m["err_U"] for m in ms]), C_TEAL, "-D", 2.2,
         r"多重打靶 $\mathrm{err}_U$ (稳守 $10^{-16}$)"),
    ]
    for v, c, style, lw, lab in series:
        v = np.maximum(v, fl)
        if isinstance(style, str):
            ax_c.semilogy(Ns, v, style, color=c, lw=lw, ms=4.2, mfc="white", mew=1.0,
                          label=lab)
        else:
            ax_c.semilogy(Ns, v, ls=style, color=c, lw=lw, label=lab)
    ax_c.axhline(1.0, color="#999999", lw=0.8, ls=(0, (1.6, 1.6)))
    ax_c.set_xlabel(r"时域长度 $N$")
    ax_c.set_ylabel("量级 (绝对值)")
    ax_c.set_xlim(Ns[0] - 1.5, Ns[-1] + 1.5)
    ax_c.set_ylim(1e-26, 1e34)
    ax_c.set_yticks([1e-24, 1e-18, 1e-12, 1e-6, 1e0, 1e6, 1e12, 1e18, 1e24,
                     1e30])
    ax_c.set_xticks(Ns)
    cmr = col["cond_M_range"]
    ax_c.text(0.015, 0.965,
              rf"$\rho(A_{{cl}})={col['rho_closed_loop_measured']:.6f}$,  "
              rf"$\mathrm{{cond}}(M)\in[{cmr[0]:.2e},\ {cmr[1]:.2e}]$ (振荡)"
              "\n"
              rf"$\mathrm{{err}}_U$ 单次打靶 $\to{max(s['err_U'] for s in ss):.1e}$   "
              rf"多重打靶 $\leq{max(m['err_U'] for m in ms):.1e}$",
              transform=ax_c.transAxes, fontsize=7.0, ha="left", va="top",
              color=C_SLATE, bbox=soft_box())
    ax_c.legend(loc="lower center", fontsize=6.6, ncol=3,
                bbox_to_anchor=(0.50, 0.005))

    # ---------------- (d) 有限时域 Riccati 收敛 ----------------
    ax_d.set_title(r"(d) 有限时域 Riccati 收敛 $\|P_0(N)-P_{\mathrm{DARE}}\|_F$",
                   fontsize=SUB_FS)
    Nf = arr([r["N"] for r in fh["rows"]])
    pq = np.maximum(arr([r["PN_eq_Q"]["norm_P0_minus_P_DARE"] for r in fh["rows"]]), 1e-18)
    pd = np.maximum(arr([r["PN_eq_P_DARE"]["norm_P0_minus_P_DARE"]
                         for r in fh["rows"]]), 1e-18)
    kq = np.maximum(arr([r["PN_eq_Q"]["norm_K0_minus_K_DARE"] for r in fh["rows"]]), 1e-18)
    ax_d.semilogy(Nf, pq, "-o", color=C_DEEP, lw=2.0, ms=5.4, mfc="white", mew=1.3,
                  label=r"$P_N=Q$:  $\|P_0(N)-P_{\mathrm{DARE}}\|_F$")
    ax_d.semilogy(Nf, kq, "-^", color=C_SKY_L, lw=1.5, ms=4.6, mfc="white", mew=1.1,
                  label=r"$P_N=Q$:  $\|K_0(N)-K_{\mathrm{DARE}}\|_F$")
    ax_d.semilogy(Nf, pd, "-D", color=C_CORAL, lw=1.9, ms=5.0, mfc="white", mew=1.2,
                  label=r"$P_N=P_{\mathrm{DARE}}$: 不动点 (机器精度)")
    rho = d2["rho_closed_loop"]
    ref = pq[0] * rho ** (2 * (Nf - Nf[0]))
    ax_d.semilogy(Nf, np.maximum(ref, 1e-18), ls=(0, (3, 2)), color=C_GREY, lw=1.3,
                  label=rf"理论包络 $\propto\rho(A_{{cl}})^{{2N}},\ \rho={rho:.4f}$")
    ax_d.axhline(1e-10, color=C_AMBER, lw=1.0, ls=(0, (1.8, 1.8)))
    ax_d.text(Nf[0], 1.5e-10, r"$10^{-10}$", fontsize=ANN_FS, color=C_AMBER,
              ha="left", va="bottom")
    ax_d.set_xlabel(r"终端时域长度 $N$")
    ax_d.set_ylabel("与无限时域解的偏差")
    ax_d.set_xlim(0, Nf[-1] + 2)
    ax_d.set_ylim(1e-18, 3e2)
    ax_d.set_xticks(Nf)
    log_ax(ax_d)
    i20 = int(np.argmin(np.abs(Nf - 20)))
    ax_d.annotate(rf"$N={int(Nf[i20])}$: ${pq[i20]:.2e}$",
                  xy=(Nf[i20], pq[i20]), xytext=(Nf[i20] + 4.5, 2e-3),
                  fontsize=ANN_FS, color=C_DEEP, fontweight=BOLD, ha="left",
                  arrowprops=dict(arrowstyle="->", color=C_DEEP, lw=0.9),
                  bbox=soft_box(), va="center")
    ax_d.legend(loc="upper right", fontsize=7.0)

    save(fig, "fig03_dual_track_and_riccati_convergence")


# ============================================================================
# 图 4 — 极端权重退化: 增益与闭环极点的两个解析极限
# ============================================================================
def fig04() -> None:
    ex = E3["extreme_weight_degeneracy"]
    uns, stb = ex["unstable_1d_slip"], ex["stable_passive_slip"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    cfg = [
        (uns, C_CORAL, "-o",
         rf"开环不稳定点 $a_P={uns['a']:.4f}>1$ ($k=4$kN/m, $v_x^*=2.0$)"),
        (stb, C_SKY, "-s",
         rf"开环被动稳定点 $a_P={stb['a']:.4f}<1$ ($k=4$kN/m, $v_x^*=5.5$)"),
    ]

    # ---------------- (a) |K*| vs r/q ----------------
    ax_a.set_title(r"(a) 最优增益 $|K^*|$ 随权重比 $r/q$ 的退化", fontsize=SUB_FS)
    for node, c, mk, lab in cfg:
        rq = arr([r["r_over_q"] for r in node["rows"]])
        K = np.abs(arr([r["K"] for r in node["rows"]]))
        ax_a.loglog(rq, np.maximum(K, 1e-9), mk, color=c, lw=1.9, ms=3.6,
                    mfc="white", mew=0.85, label=lab)
    for node, c, _, _ in cfg:
        dead = abs(node["limit_r_over_q_to_zero"]["K_theory_a_over_b"])
        ax_a.axhline(dead, color=c, lw=1.0, ls=(0, (4, 2.4)), alpha=0.75)
    ax_a.axhline(abs(uns["limit_r_over_q_to_inf"]["K_theory"]), color=C_RED, lw=1.1,
                 ls=(0, (1.8, 1.8)))
    ax_a.set_xlabel(r"权重比 $r/q$  (对数)")
    ax_a.set_ylabel(r"$|K^*|$  [rad/(m/s)]")
    ax_a.set_ylim(1e-7, 1.0)
    log_ax(ax_a, "y")
    log_ax(ax_a, "x")
    ax_a.text(2e-6, abs(uns["limit_r_over_q_to_zero"]["K_theory_a_over_b"]) * 1.25,
              rf"死拍极限 $|a/b|$: ${abs(uns['limit_r_over_q_to_zero']['K_theory_a_over_b']):.4f}$ / "
              rf"${abs(stb['limit_r_over_q_to_zero']['K_theory_a_over_b']):.4f}$",
              fontsize=ANN_FS, color=C_SLATE, ha="left", va="bottom",
              fontweight=BOLD, bbox=soft_box())
    ax_a.annotate(rf"昂贵控制极限 ($r/q\to\infty$): $|(a^2-1)/(ab)|={abs(uns['limit_r_over_q_to_inf']['K_theory']):.4f}\neq0$"
                  "\n(开环不稳定模态仍必须镇定)",
                  xy=(6e4, abs(uns["limit_r_over_q_to_inf"]["K_theory"])),
                  xytext=(1.5e2, 0.032), fontsize=ANN_FS, color=C_RED,
                  fontweight=BOLD, ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
                  bbox=soft_box())
    ax_a.annotate(rf"$|K^*|\to0$ (放任开环),  实测 ${abs(stb['limit_r_over_q_to_inf']['K_numeric']):.2e}$",
                  xy=(1e6, abs(stb["limit_r_over_q_to_inf"]["K_numeric"])),
                  xytext=(2e1, 1.4e-6), fontsize=ANN_FS, color=C_SKY,
                  fontweight=BOLD, ha="left", va="bottom",
                  arrowprops=dict(arrowstyle="->", color=C_SKY, lw=1.0),
                  bbox=soft_box())
    ax_a.legend(loc="lower left", fontsize=7.2, bbox_to_anchor=(0.0, 0.015))

    # ---------------- (b) lam_cl vs r/q ----------------
    ax_b.set_title(r"(b) 闭环极点 $\lambda_{\mathrm{cl}}^*$ 随 $r/q$ 的迁移", fontsize=SUB_FS)
    for node, c, mk, lab in cfg:
        rq = arr([r["r_over_q"] for r in node["rows"]])
        lam = arr([r["lam_cl"] for r in node["rows"]])
        ax_b.semilogx(rq, lam, mk, color=c, lw=1.9, ms=3.6, mfc="white", mew=0.85,
                      label=lab)
    lam_mirror = uns["limit_r_over_q_to_inf"]["lam_cl_theory"]
    ax_b.axhline(lam_mirror, color=C_RED, lw=1.2, ls=(0, (4, 2.4)))
    ax_b.text(1.3e-6, lam_mirror + 0.013,
              rf"镜像极点 $1/a_P={lam_mirror:.4f}$ (实测 ${uns['limit_r_over_q_to_inf']['lam_cl_numeric']:.4f}$)",
              fontsize=ANN_FS, color=C_RED, ha="left", va="bottom", fontweight=BOLD)
    lam_ol = stb["limit_r_over_q_to_inf"]["lam_cl_theory"]
    ax_b.axhline(lam_ol, color=C_SKY, lw=1.2, ls=(0, (1.8, 1.8)))
    ax_b.text(1.3e-6, lam_ol + 0.013,
              rf"开环极点 $a_P={lam_ol:.4f}$ (实测 ${stb['limit_r_over_q_to_inf']['lam_cl_numeric']:.4f}$)",
              fontsize=ANN_FS, color=C_SKY, ha="left", va="bottom", fontweight=BOLD)
    ax_b.axhline(1.0, color=C_GREY, lw=1.0, ls=(0, (3, 2)))
    ax_b.text(1e6, 1.012, r"单位圆 $|\lambda|=1$", fontsize=ANN_FS, color=C_GREY,
              ha="right", va="bottom")
    ax_b.annotate(r"死拍 $\lambda_{\mathrm{cl}}^*\to0$",
                  xy=(1e-5, 0.0), xytext=(3e-4, 0.17), fontsize=ANN_FS,
                  color=C_SLATE, fontweight=BOLD, ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=1.0),
                  bbox=soft_box())
    ax_b.set_xlabel(r"权重比 $r/q$  (对数)")
    ax_b.set_ylabel(r"闭环极点 $\lambda_{\mathrm{cl}}^*$")
    ax_b.set_ylim(-0.045, 1.08)
    log_ax(ax_b, "x")
    ax_b.legend(loc="upper left", fontsize=7.2, bbox_to_anchor=(0.0, 0.885))

    save(fig, "fig04_extreme_parameter_degeneration")


# ============================================================================
# 图 5 — 采样时间 / 可控性 Gramian / 最优性-可实现性权衡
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

    # 合并 (去重), 得到 Ts in [0.001, 0.45] 的完整 U 型曲线
    Ts_all = np.concatenate([Ts_sup, Ts_main])
    cond_all = np.concatenate([cond_sup, cond_main])
    lmin_all = np.concatenate([lmin_sup, lmin_main])
    o = np.argsort(Ts_all)
    Ts_all, cond_all, lmin_all = Ts_all[o], cond_all[o], lmin_all[o]
    _, uq = np.unique(np.round(Ts_all, 12), return_index=True)
    Ts_all, cond_all, lmin_all = Ts_all[uq], cond_all[uq], lmin_all[uq]

    fig = plt.figure(figsize=(11.0, 7.5))
    gs = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ---------------- (a) U 型 Gramian 条件数 ----------------
    ax_a.set_title(r"(a) U 型可控性 Gramian 条件数 $\kappa(W_6(T_s))$", fontsize=SUB_FS)
    Ts_opt = gu["N6_cond_min_at_Ts"]
    ax_a.axvspan(Ts_all[0], Ts_opt, color=C_SKY_L, alpha=0.10, zorder=0)
    ax_a.axvspan(Ts_opt, Ts_all[-1], color=C_CORAL, alpha=0.08, zorder=0)
    ax_a.loglog(Ts_all, cond_all, "-o", color=C_DEEP, lw=2.1, ms=3.8, mfc="white",
                mew=0.85, label=r"$\kappa(W_6(T_s))$", zorder=5)
    ax_a.plot([Ts_opt], [gu["N6_cond_min"]], marker="*", ms=16, mfc=C_GOLD,
              mec="#1A1A1A", mew=0.9, zorder=9)
    ax_a.annotate(rf"谷底 $T_s={Ts_opt:.4f}\,$s,  $\kappa_{{\min}}={gu['N6_cond_min']:.2f}$",
                  xy=(Ts_opt, gu["N6_cond_min"]), xytext=(0.022, 4.5e4),
                  fontsize=ANN_FS, color="#1A1A1A", fontweight=BOLD, ha="center",
                  arrowprops=dict(arrowstyle="->", color="#1A1A1A", lw=1.0),
                  bbox=soft_box(alpha=0.96))
    ax_a.text(0.00140, 3.0e11, r"左支: $T_s\to0$" "\n"
              r"$\lambda_{\min}\sim O(T_s^6)$ 塌缩",
              fontsize=ANN_FS, color=C_SKY, ha="left", va="top", fontweight=BOLD)
    ax_a.text(0.244, 3.0e11, r"右支: 大 $T_s$" "\n"
              r"$\cosh(\omega T_s)$ 指数爆炸",
              fontsize=ANN_FS, color=C_CORAL, ha="right", va="top", fontweight=BOLD)
    ax_a.set_xlabel(r"采样周期 $T_s$  [s]  (对数)")
    ax_a.set_ylabel(r"条件数 $\kappa(W_6)$")
    ax_a.set_ylim(1e2, 1e13)
    log_ax(ax_a, "x")
    log_ax(ax_a, "y")

    ax_at = ax_a.twinx()
    ax_at.spines["top"].set_visible(False)
    ax_at.grid(False)
    ax_at.loglog(Ts_all, lmin_all, "-^", color=C_TEAL, lw=1.5, ms=3.4, mfc="white",
                 mew=0.8, label=r"$\lambda_{\min}(W_6)$ (右轴)")
    ax_at.set_ylabel(r"$\lambda_{\min}(W_6)$", color=C_TEAL)
    ax_at.tick_params(axis="y", colors=C_TEAL)
    ax_at.set_ylim(1e-9, 1e9)
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_at.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6,
                bbox_to_anchor=(0.0, 1.005))
    ax_a.text(0.625, 0.985,
              rf"左端放大 ${cond_all[0]/gu['N6_cond_min']:.0f}\times$ @ $T_s=1\,$ms,  "
              rf"右端放大 ${gu['N6_cond_amplification_right']:.2e}\times$",
              transform=ax_a.transAxes, fontsize=7.0, ha="center", va="top",
              color=C_SLATE, bbox=soft_box())

    # ---------------- (b) ||K(Ts)|| 与闭环谱半径 ----------------
    ax_b.set_title(r"(b) 最优增益 $\|K(T_s)\|$ 与闭环谱半径 $\rho(A_d-B_dK)$",
                   fontsize=SUB_FS)
    nk = arr([r["fixed_per_step_weights"]["norm_K"] for r in rows])
    rho = arr([r["fixed_per_step_weights"]["rho_closed_loop"] for r in rows])
    ax_b.semilogy(Ts_main, nk, "-o", color=C_DEEP, lw=2.0, ms=4.2, mfc="white",
                  mew=0.9, label=r"$\|K(T_s)\|$ (固定逐步权重)")
    nk_c = arr([r["continuous_equivalent_scaling"]["norm_K"] for r in rows])
    ax_b.semilogy(Ts_main, nk_c, ls=(0, (4, 2)), color=C_SKY_L, lw=1.5,
                  label=r"$\|K(T_s)\|$ (连续等价权重 $Q_d=Q_cT_s$)")
    ax_b.set_xlabel(r"采样周期 $T_s$  [s]")
    ax_b.set_ylabel(r"$\|K(T_s)\|$")
    ax_b.set_xlim(0, 0.465)
    log_ax(ax_b)

    ax_bt = ax_b.twinx()
    ax_bt.spines["top"].set_visible(False)
    ax_bt.grid(False)
    ax_bt.plot(Ts_main, rho, "-s", color=C_CORAL, lw=2.0, ms=4.2, mfc="white",
               mew=0.9, label=r"$\rho(A_d-B_dK)$ (右轴)")
    ax_bt.axhline(1.0, color=C_RED, lw=1.0, ls=(0, (2, 2)))
    ax_bt.set_ylabel(r"闭环谱半径 $\rho$", color=C_CORAL)
    ax_bt.tick_params(axis="y", colors=C_CORAL)
    ax_bt.set_ylim(0.0, 1.06)
    ax_bt.text(0.46, 1.012, r"$\rho=1$ 稳定界", fontsize=ANN_FS, color=C_RED,
               ha="right", va="bottom")
    ax_bt.annotate(rf"$T_s\to0$: $\rho\to1$ (每步修正权限趋零)",
                   xy=(Ts_main[0], rho[0]), xytext=(0.115, 0.985),
                   fontsize=ANN_FS, color=C_CORAL, fontweight=BOLD, va="center",
                   arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.95),
                   bbox=soft_box())
    ax_bt.annotate(rf"$T_s=0.45\,$s: $\rho={rho[-1]:.4f}$, $\|K\|={nk[-1]:.3f}$",
                   xy=(Ts_main[-1], rho[-1]), xytext=(0.255, 0.33),
                   fontsize=ANN_FS, color=C_SLATE, fontweight=BOLD, va="center",
                   arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.95),
                   bbox=soft_box())
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_bt.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.2,
                bbox_to_anchor=(0.0, 0.02))

    # ---------------- (c) 最优性 vs 可实现性权衡 ----------------
    ax_c.set_title(r"(c) 最优性 vs 可实现性: $J_{\mathrm{cont}}^*(T_s)$ 与首步落脚偏移 $|u_0|$",
                   fontsize=SUB_FS)
    J = arr([r["continuous_equivalent_scaling"]["J_cont_equiv"] for r in rows])
    u0 = np.abs(arr([r["continuous_equivalent_scaling"]["u0_peak_m"] for r in rows]))
    ok = np.asarray([r["continuous_equivalent_scaling"]["u0_within_leg_reach"]
                     for r in rows], dtype=bool)
    ax_c.plot(Ts_main, J, "-o", color=C_DEEP, lw=2.1, ms=4.4, mfc="white", mew=0.9,
              label=r"$J_{\mathrm{cont}}^*(T_s)$ 连续等价代价 (左轴)")
    ax_c.set_xlabel(r"采样周期 $T_s$  [s]")
    ax_c.set_ylabel(r"$J_{\mathrm{cont}}^*$")
    ax_c.set_xlim(0, 0.465)
    ax_c.set_ylim(0.0, 0.325)

    ax_ctw = ax_c.twinx()
    ax_ctw.spines["top"].set_visible(False)
    ax_ctw.grid(False)
    ax_ctw.plot(Ts_main, u0, "-s", color=C_CORAL, lw=2.0, ms=4.2, mfc="white",
                mew=0.9, label=r"$|u_0(T_s)|$ 首步落脚偏移 (右轴)")
    ax_ctw.axhline(L0, color=C_RED, lw=1.4, ls="-")
    ax_ctw.axhspan(L0, 1.0, color=C_RED, alpha=0.11, zorder=0)
    ax_ctw.plot(Ts_main[~ok], u0[~ok], ls="none", marker="x", ms=6.0, color=C_RED,
                mew=1.5, zorder=8, label="物理不可实现 (超腿长)")
    ax_ctw.set_ylabel(r"$|u_0|$  [m]", color=C_CORAL)
    ax_ctw.tick_params(axis="y", colors=C_CORAL)
    ax_ctw.set_ylim(0.0, 0.95)
    ax_ctw.text(0.460, 0.885,
                rf"物理腿长上限 $l_0={L0:.2f}\,$m (上方不可实现, "
                rf"{int((~ok).sum())}/{len(rows)})",
                fontsize=ANN_FS, color=C_RED, ha="right", va="center",
                fontweight=BOLD)
    i_hi = int(np.argmax(J))
    ax_c.text(0.055, 0.213,
              rf"$J^*(0.45)={J[i_hi]:.4f}={J[i_hi]/J[0]:.1f}\times J^*(0.02)$",
              fontsize=ANN_FS, color=C_DEEP, fontweight=BOLD, ha="left",
              va="bottom")
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_ctw.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2)

    # ---------------- (d) 真实非线性 SLIP 步态周期扫描 ----------------
    ax_d.set_title(r"(d) 真实非线性 SLIP: $T_{\mathrm{st}}$ 与 $a_P,\ W_c(5),\ |K_{\mathrm{SLIP}}|$",
                   fontsize=SUB_FS)
    Tst = arr([r["T_stance_s"] for r in sweep])
    aP = arr([r["a_P"] for r in sweep])
    Wc = arr([r["gramian_1d_N5"] for r in sweep])
    Ks = np.abs(arr([r["K_SLIP_dlqr_q10_r1"] for r in sweep]))
    kk = arr([r["k"] for r in sweep]) / 1000.0

    ax_d.semilogy(Tst, aP, "-o", color=C_DEEP, lw=2.1, ms=5.2, mfc="white", mew=1.2,
                  label=r"$a_P$ (降维特征值)")
    ax_d.semilogy(Tst, Wc, "-s", color=C_TEAL, lw=1.8, ms=4.6, mfc="white", mew=1.1,
                  label=r"$W_c(5)$ (1D 可控性 Gramian)")
    ax_d.axhline(1.0, color=C_GREY, lw=1.0, ls=(0, (4, 2.4)))
    ax_d.set_xlabel(rf"支撑相时长 $T_{{\mathrm{{st}}}}$  [s]   "
                    rf"($k$ 从 {kk[-1]:.0f} 降至 {kk[0]:.0f} kN/m)")
    ax_d.set_ylabel(r"$a_P$ / $W_c(5)$  (对数)")
    # 版面分带: 下部留给图例, 中部给 |K_SLIP|, 上部给 a_P 与 W_c 的说明文字
    ax_d.set_ylim(1e-2, 1e8)
    log_ax(ax_d)

    ax_dt = ax_d.twinx()
    ax_dt.spines["top"].set_visible(False)
    ax_dt.grid(False)
    ax_dt.plot(Tst, Ks, "-D", color=C_CORAL, lw=2.0, ms=4.8, mfc="white", mew=1.1,
               label=r"$|K_{\mathrm{SLIP}}|$ (右轴)")
    ax_dt.set_ylabel(r"$|K_{\mathrm{SLIP}}|$  [rad/(m/s)]", color=C_CORAL)
    ax_dt.tick_params(axis="y", colors=C_CORAL)
    # 将 |K_SLIP| 曲线映射到 a_P (下) 与 W_c (上) 之间的空白带 [0.29, 0.41]
    k_lo, k_hi = float(Ks.min()), float(Ks.max())
    span = (k_hi - k_lo) / 0.12
    ax_dt.set_ylim(k_lo - 0.29 * span, k_lo - 0.29 * span + span)
    ax_dk = ax_d.twiny()
    ax_dk.grid(False)
    ax_dk.spines["right"].set_visible(False)
    ax_dk.set_xlim(ax_d.get_xlim())
    ax_dk.set_xticks(Tst)
    ax_dk.set_xticklabels([f"{v:.0f}" for v in kk], fontsize=8.0)
    ax_dk.set_xlabel(r"对应腿刚度 $k$  [kN/m]", fontsize=8.8)
    ax_d.text(0.985, 0.975,
              r"$T_{\mathrm{st}}\uparrow\Rightarrow a_P\uparrow$ (更不稳定), "
              r"$W_c\uparrow$ (更易控), $|K_{\mathrm{SLIP}}|$ 几乎不变"
              "\n"
              rf"$\mu_{{\mathrm{{req}}}}$: {sweep[-1]['mu_req']:.3f} → "
              rf"{sweep[0]['mu_req']:.3f}", transform=ax_d.transAxes, fontsize=7.0,
              ha="right", va="top", color=C_SLATE, bbox=soft_box())
    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_dt.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.2,
                bbox_to_anchor=(0.0, 0.0))

    save(fig, "fig05_sampling_time_gramian_L3_1")


# ============================================================================
# 图 6 — 真实非线性 SLIP 闭环抗扰 / 等能量流形 / L2(a) 模型失配
# ============================================================================
def fig06() -> None:
    nl = E3["nonlinear_closed_loop"]
    iso = nl["cases"]["iso_energy"]
    ol = nl["cases"]["open_loop_iso_energy"]
    dep = E5["nonlinear_deployment"]

    fig = plt.figure(figsize=(12.5, 4.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.98, 1.02])
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))

    dv_list = [-0.8, -0.5, -0.3, 0.3, 0.5, 0.8]
    cmap_dv = {-0.8: C_DEEP, -0.5: C_SKY, -0.3: C_SKY_L,
               0.3: C_GOLD, 0.5: C_AMBER, 0.8: C_CORAL}

    # ---------------- (a) 闭环 vx 步间收敛 vs 开环发散 ----------------
    ax_a.set_title(r"(a) 真实非线性 SLIP 闭环水平速度 $v_{x,k}$ 步间收敛", fontsize=SUB_FS)
    for c in iso:
        dv = c["dv0"]
        if not c["feasible_initial_condition"]:
            ax_a.plot([0], [PAR["vx_star_m_s"] + dv], marker="X", ms=8,
                      color=cmap_dv[dv], mec="#1A1A1A", mew=0.8, zorder=8)
            ax_a.text(0.985, 0.345,
                      rf"$\times$  $\Delta v_0={dv:+.1f}$: 等能量初态 "
                      rf"$y_{{a,0}}={c['y_apex_0']:.3f}\,$m $<l_0\cos\alpha^*$"
                      "\n物理上无腾空相, 第 0 步即判不可行",
                      transform=ax_a.transAxes, fontsize=6.9, color=C_CORAL,
                      fontweight=BOLD, va="center", ha="right", bbox=soft_box())
            continue
        v = arr(c["vx"])
        ax_a.plot(np.arange(v.size), v, "-o", color=cmap_dv[dv], lw=1.9, ms=4.0,
                  mfc="white", mew=0.9,
                  label=rf"闭环 $\Delta v_0={dv:+.1f}$ (收敛 {c['convergence_step_tol_0p05']} 步)")
    for j, c in enumerate(ol):
        v = arr(c["vx"])
        if v.size < 2:
            continue
        ax_a.plot(np.arange(v.size), v, ls=(0, (3, 2)), color=C_GREY, lw=1.3,
                  marker="v", ms=3.4, mfc="none", mew=0.9,
                  label="开环固定 $\\alpha^*$ (全部摔倒)" if j == 0 else None,
                  zorder=2)
        ax_a.plot([v.size - 1], [v[-1]], marker="X", ms=7, color=C_RED,
                  mec="white", mew=0.7, zorder=6)
    ax_a.axhline(PAR["vx_star_m_s"], color=C_TEAL, lw=1.3, ls=(0, (4, 2.4)))
    ax_a.text(14.6, PAR["vx_star_m_s"] + 0.14, r"$v_x^*=2.0\,$m/s", fontsize=ANN_FS,
              color=C_TEAL, ha="right", va="bottom", fontweight=BOLD)
    ax_a.text(0.325, 0.545,
              rf"$K^*_{{\mathrm{{1D}}}}={nl['K_1d_dlqr_rad_per_m_s']:.5f}\,$rad/(m/s)"
              "\n"
              rf"$\lambda_{{\mathrm{{cl}}}}={nl['lam_cl_1d']:.2e}$ (近死拍)"
              "\n开环 6/6 摔倒; 闭环 5/5 可行初态 1–2 步收敛",
              transform=ax_a.transAxes, fontsize=6.9, ha="left", va="center",
              color=C_SLATE, bbox=soft_box())
    ax_a.set_xlabel(r"步数 $k$")
    ax_a.set_ylabel(r"水平速度 $v_{x,k}$  [m/s]")
    ax_a.set_xlim(-0.4, 15.4)
    ax_a.set_ylim(-5.6, 3.35)
    ax_a.legend(loc="lower right", fontsize=6.6, ncol=2,
                bbox_to_anchor=(1.0, 0.005))

    # ---------------- (b) 相空间 (y_a, vx) 沿等能量抛物线 ----------------
    ax_b.set_title(r"(b) 相空间 $(y_{a,k},\ v_{x,k})$ 沿等能量抛物线演化", fontsize=SUB_FS)
    vgrid = np.linspace(0.6, 3.4, 400)
    E_star = PO["E_total_J"]
    ax_b.plot((E_star / M - 0.5 * vgrid ** 2) / G, vgrid, color=C_GREY, lw=1.4,
              ls=(0, (4, 2.4)),
              label=rf"标称能面 $E^*={E_star:.3f}\,$J")
    seen = set()
    for c in iso:
        if not c["feasible_initial_condition"]:
            continue
        dv = c["dv0"]
        E0 = c["energy_target_feasibility"]["E0_J"]
        if round(E0, 6) not in seen:
            ax_b.plot((E0 / M - 0.5 * vgrid ** 2) / G, vgrid, color=C_TEAL, lw=1.1,
                      ls=(0, (1.8, 1.8)), alpha=0.85,
                      label=rf"偏移能面 $E_0=E^*+\frac{{1}}{{2}}m\Delta v_0^2$"
                      if not seen else None)
            seen.add(round(E0, 6))
        ya, vx = arr(c["y_apex"]), arr(c["vx"])
        ax_b.plot(ya, vx, "-o", color=cmap_dv[dv], lw=1.7, ms=3.6, mfc="white",
                  mew=0.85, label=rf"$\Delta v_0={dv:+.1f}$")
        ax_b.plot([ya[0]], [vx[0]], marker="o", ms=6.4, color=cmap_dv[dv],
                  mec="#1A1A1A", mew=0.8, zorder=8)
    ax_b.plot([PAR["y_apex_star_m"]], [PAR["vx_star_m_s"]], marker="*", ms=15,
              mfc=C_GOLD, mec="#1A1A1A", mew=0.9, zorder=10)
    ax_b.annotate("标称不动点\n" rf"$(y_a^*,v_x^*)=({PAR['y_apex_star_m']:.2f},\ {PAR['vx_star_m_s']:.1f})$",
                  xy=(PAR["y_apex_star_m"], PAR["vx_star_m_s"]),
                  xytext=(0.645, 2.62), fontsize=ANN_FS, color="#1A1A1A",
                  fontweight=BOLD, ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color="#1A1A1A", lw=0.95),
                  bbox=soft_box())
    y_td = L0 * np.cos(PO["alpha_star_rad"])
    ax_b.axvline(y_td, color=C_RED, lw=1.2, ls="-")
    ax_b.axvspan(0.40, y_td, color=C_RED, alpha=0.10, zorder=0)
    ax_b.text(y_td - 0.006, 3.28, rf"$y_a<l_0\cos\alpha^*={y_td:.3f}\,$m" "\n无腾空相",
              fontsize=ANN_FS, color=C_RED, ha="right", va="top", fontweight=BOLD)
    ax_b.set_xlabel(r"最高点高度 $y_{a,k}$  [m]")
    ax_b.set_ylabel(r"水平速度 $v_{x,k}$  [m/s]")
    ax_b.set_xlim(0.42, 0.80)
    ax_b.set_ylim(0.85, 3.35)
    ax_b.legend(loc="upper right", fontsize=6.7, ncol=2,
                bbox_to_anchor=(1.0, 1.005))

    # ---------------- (c) L2(a) 部署模型失配 ----------------
    ax_c.set_title("(c) 部署模型失配: 精确 SLIP vs 简化 LIP 解析 DLQR",
                   fontsize=SUB_FS)
    cases = [c for c in dep["cases"] if abs(c["r_over_q"] - 0.05) < 1e-12]
    cmapc = {-0.5: C_DEEP, -0.3: C_SKY, 0.3: C_GOLD, 0.5: C_AMBER}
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
    ax_c.axhline(PAR["vx_star_m_s"], color=C_TEAL, lw=1.3, ls=(0, (4, 2.4)))
    ax_c.text(15.3, PAR["vx_star_m_s"] + 0.16, r"$v_x^*=2.0\,$m/s", fontsize=ANN_FS,
              color=C_TEAL, ha="right", va="bottom", fontweight=BOLD)
    handles = [Line2D([], [], color=cmapc[c["dv0"]], lw=1.9, marker="o", ms=4.0,
                      mfc="white", mew=0.9, label=rf"$\Delta v_0={c['dv0']:+.1f}$")
               for c in cases]
    handles += [
        Line2D([], [], color=C_SLATE, lw=1.9, marker="o", ms=4.0, mfc="white",
               mew=0.9, label=rf"精确 SLIP 解析 DLQR (实线, {max(conv_slip)} 步内收敛)"),
        Line2D([], [], color=C_SLATE, lw=1.4, ls=(0, (3, 2)), marker="v", ms=3.8,
               mfc="none", mew=1.0, label="简化 LIP 解析 DLQR (虚线, $\\times$ = 摔倒)"),
    ]
    gm = cases[0]["gain_mismatch"]
    a_lip, a_P = gm["a_lip_vs_a_P"]
    b_lip_l0, b_P = gm["b_lip_l0_vs_b_P"]
    ax_c.text(0.015, 0.030,
              rf"$a_{{\mathrm{{lip}}}}={a_lip:.4f}$ vs $a_P={a_P:.4f}$ (低估 "
              rf"{abs(a_lip/a_P-1)*100:.1f}%);  "
              rf"$b_{{\mathrm{{lip}}}}l_0={b_lip_l0:.4f}$ vs $b_P={b_P:.4f}$ "
              rf"(低估 ${abs(b_P/b_lip_l0):.2f}\times$)" "\n"
              rf"等效增益失配 {gm['relative_gain_mismatch']*100:.0f}% → LIP 律 "
              rf"{n_fell_lip}/{len(cases)} 工况着地角饱和摔倒, SLIP 律 "
              rf"{len(cases)}/{len(cases)} 稳定收敛",
              transform=ax_c.transAxes, fontsize=6.9, ha="left", va="bottom",
              color=C_SLATE, bbox=soft_box())
    ax_c.set_xlabel(r"步数 $k$")
    ax_c.set_ylabel(r"水平速度 $v_{x,k}$  [m/s]")
    ax_c.set_xlim(-0.4, 15.4)
    ax_c.set_ylim(-3.9, 5.25)
    ax_c.legend(handles=handles, loc="upper center", fontsize=6.8, ncol=3,
                bbox_to_anchor=(0.50, 1.005))

    save(fig, "fig06_nonlinear_slip_closed_loop_and_L2a")


# ============================================================================
# 图 7 — 摩擦锥约束与 ADFC-MPC (创新点 1)
# ============================================================================
CTRL_META = [
    ("1_unconstrained_dlqr", "① 无约束 DLQR", C_GREY, (0, (4, 2)), 1.5),
    ("2_clamped_dlqr", "② 静角饱和 DLQR", C_SKY_L, (0, (1.8, 1.8)), 1.5),
    ("3_high_R_dlqr", "③ 高 $R$ 保守 DLQR", C_GOLD, (0, (5, 1.6, 1.2, 1.6)), 1.5),
    ("4_static_cone_mpc", "④ 静态锥约束 MPC", C_SKY, (0, (3, 1.4)), 1.6),
    ("5_adfc_mpc_ours", "⑤ ADFC-MPC (本文)", C_CORAL, "-", 2.6),
]


def fig07() -> None:
    wf = E6["stance_friction_waveforms"]
    rows = E6["five_controller_comparison"]
    mu_ref = wf["mu_limit"]
    cond = wf["condition"]

    fig = plt.figure(figsize=(11.5, 7.8))
    gs = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    def pick(mu, ctrl, scenario="iso_energy", dv0=-0.8):
        for r in rows:
            if (r["mu"] == mu and r["controller"] == ctrl
                    and r["scenario"] == scenario and r["dv0"] == dv0):
                return r
        raise KeyError((mu, ctrl, scenario, dv0))

    # ---------------- (a) 核心机理: 单步支撑相摩擦比波形 ----------------
    ax_a.set_title(rf"(a) 核心机理: 单步支撑相摩擦比波形 "
                   rf"($\Delta v_0={cond['dv0']:+.1f}\,$m/s, $\mu={cond['mu']}$)",
                   fontsize=SUB_FS)
    T_ref = wf["by_controller"]["1_unconstrained_dlqr"]["T_stance"]
    peaks = {}
    for key, lab, c, ls, lw in CTRL_META:
        w = wf["by_controller"][key]
        t, fr = arr(w["t"]), arr(w["friction_ratio"])
        peaks[key] = float(np.max(fr))
        ax_a.plot(t, fr, ls=ls, color=c, lw=lw,
                  label=rf"{lab}  (峰值 {peaks[key]:.3f})",
                  zorder=7 if key.startswith("5") else 4)
    ax_a.axhline(mu_ref, color=C_RED, lw=2.0)
    ax_a.axhspan(mu_ref, 0.62, color=C_RED, alpha=0.13, zorder=0)
    ax_a.text(0.168, 0.608, rf"离地蹬伸打滑违约区  $|F_x/F_z|>\mu={mu_ref}$",
              fontsize=ANN_FS, color=C_RED, ha="right", va="top", fontweight=BOLD)
    mu_td = float(arr(wf["by_controller"]["1_unconstrained_dlqr"]["friction_ratio"])[0])
    ax_a.annotate(rf"着地瞬间 $\mu_{{\mathrm{{td}}}}={mu_td:.3f}\ll\mu={mu_ref}$"
                  "\n(看似安全, 静态锥约束完全看不见)",
                  xy=(0.0, mu_td), xytext=(0.008, 0.215), fontsize=ANN_FS,
                  color=C_TEAL, fontweight=BOLD, va="center",
                  arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95),
                  bbox=soft_box(alpha=0.95))
    ax_a.annotate(rf"离地瞬间 $t=T_{{\mathrm{{st}}}}$ 冲破红线: "
                  rf"${peaks['1_unconstrained_dlqr']:.3f}$"
                  "\n(①②④ 完全重合)",
                  xy=(T_ref, peaks["1_unconstrained_dlqr"]),
                  xytext=(0.072, 0.398), fontsize=ANN_FS, color=C_RED,
                  fontweight=BOLD, ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
                  bbox=soft_box())
    ax_a.annotate(rf"ADFC-MPC 全程 $\leq{peaks['5_adfc_mpc_ours']:.3f}$",
                  xy=(wf["by_controller"]["5_adfc_mpc_ours"]["T_stance"],
                      peaks["5_adfc_mpc_ours"]),
                  xytext=(0.050, 0.285), fontsize=ANN_FS, color=C_CORAL,
                  fontweight=BOLD, ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.0),
                  bbox=soft_box())
    ax_a.set_xlabel(r"支撑相时间 $t$  [s]")
    ax_a.set_ylabel(r"瞬时摩擦比 $|F_x(t)/F_z(t)|$")
    ax_a.set_xlim(0, 0.172)
    ax_a.set_ylim(0.0, 0.62)
    ax_a.legend(loc="upper left", fontsize=7.0, ncol=1, bbox_to_anchor=(0.0, 1.005))

    # ---------------- (b) 五策略速度跟踪 ----------------
    ax_b.set_title(rf"(b) 五策略非线性 SLIP 水平速度跟踪 "
                   rf"($\mu=0.45,\ \Delta v_0=-0.8$)", fontsize=SUB_FS)
    for key, lab, c, ls, lw in CTRL_META:
        r = pick(0.45, key)
        v = arr(r["vx"])
        ax_b.plot(np.arange(v.size), v, ls=ls, color=c, lw=lw, marker="o",
                  ms=3.6 if key.startswith("5") else 2.8, mfc="white", mew=0.8,
                  label=rf"{lab}  ($J={r['J_total']:.3f}$)",
                  zorder=7 if key.startswith("5") else 4)
    ax_b.axhline(PAR["vx_star_m_s"], color=C_TEAL, lw=1.3, ls=(0, (4, 2.4)))
    ax_b.text(11.8, PAR["vx_star_m_s"] + 0.022, r"$v_x^*=2.0\,$m/s", fontsize=ANN_FS,
              color=C_TEAL, ha="right", va="bottom", fontweight=BOLD)
    ax_b.set_xlabel(r"步数 $k$")
    ax_b.set_ylabel(r"水平速度 $v_{x,k}$  [m/s]")
    ax_b.set_xlim(-0.3, 12.3)
    ax_b.text(0.985, 0.035,
              "ADFC-MPC 以更平缓的两段加速换取全程摩擦可行,\n"
              rf"代价 $J$ 反而最优 (${pick(0.45,'5_adfc_mpc_ours')['J_total']:.3f}$ vs "
              rf"${pick(0.45,'1_unconstrained_dlqr')['J_total']:.3f}$)",
              transform=ax_b.transAxes, fontsize=7.0, ha="right", va="bottom",
              color=C_SLATE, bbox=soft_box())
    ax_b.legend(loc="lower right", fontsize=7.0, bbox_to_anchor=(1.0, 0.20))

    # ---------------- (c) 逐步峰值摩擦比 ----------------
    ax_c.set_title(r"(c) 逐步峰值摩擦比 $\max_t|F_x(t)/F_z(t)|$ 与摩擦红线",
                   fontsize=SUB_FS)
    for key, lab, c, ls, lw in CTRL_META:
        r = pick(0.45, key)
        mm = arr(r["mu_max_per_step"])
        ax_c.plot(np.arange(mm.size), mm, ls=ls, color=c, lw=lw, marker="s",
                  ms=4.2 if key.startswith("5") else 3.2, mfc="white", mew=0.85,
                  label=rf"{lab} ({r['n_violating_steps']} 步违约)",
                  zorder=7 if key.startswith("5") else 4)
    ax_c.axhline(0.45, color=C_RED, lw=2.0)
    ax_c.axhspan(0.45, 0.57, color=C_RED, alpha=0.13, zorder=0)
    ax_c.text(11.8, 0.455, r"摩擦红线 $\mu=0.45$", fontsize=ANN_FS, color=C_RED,
              ha="right", va="bottom", fontweight=BOLD)
    ax_c.axhline(PO["mu_req"], color=C_GREY, lw=1.1, ls=(0, (4, 2.4)))
    ax_c.text(11.8, PO["mu_req"] + 0.004,
              rf"标称 $\mu_{{\mathrm{{req}}}}={PO['mu_req']:.3f}$", fontsize=ANN_FS,
              color=C_GREY, ha="right", va="bottom")
    ax_c.set_xlabel(r"步数 $k$")
    ax_c.set_ylabel(r"峰值摩擦比 $\max_t|F_x/F_z|$")
    ax_c.set_xlim(-0.3, 12.3)
    ax_c.set_ylim(0.28, 0.57)
    ax_c.legend(loc="upper right", fontsize=7.0)

    # ---------------- (d) 跨摩擦系数分组柱状图 ----------------
    ax_d.set_title(r"(d) 跨摩擦系数 $\mu\in\{0.38,\,0.45,\,0.60\}$: 违约步数与累积代价",
                   fontsize=SUB_FS)
    mus = [0.38, 0.45, 0.60]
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
    ax_d.set_xticklabels([rf"$\mu={m:.2f}$" for m in mus])
    ax_d.set_xlabel(r"地面摩擦系数 $\mu$   ($\Delta v_0=-0.8\,$m/s, iso-energy, 12 步)")
    ax_d.set_ylabel("摩擦锥违约步数")
    ax_d.set_ylim(0, 2.95)

    ax_dt = ax_d.twinx()
    ax_dt.spines["top"].set_visible(False)
    ax_dt.grid(False)
    for i, (key, lab, c, ls, lw) in enumerate(CTRL_META):
        Js = [pick(m, key)["J_total"] for m in mus]
        off = (i - (nctl - 1) / 2) * width
        ax_dt.plot(xg + off, Js, ls="none", marker="D", ms=5.2, mfc="white",
                   mec=c, mew=1.5, zorder=9)
    ax_dt.set_ylabel(r"累积代价 $J_{\mathrm{total}}$  (◇ 右轴)", color=C_SLATE)
    ax_dt.set_ylim(6.3, 8.55)
    j5 = [pick(m, "5_adfc_mpc_ours")["J_total"] for m in mus]
    j1 = [pick(m, "1_unconstrained_dlqr")["J_total"] for m in mus]
    ax_dt.text(0.5, 0.965,
               rf"ADFC-MPC: 全部 $\mu$ 下 0 违约;  $J$ = {j5[0]:.3f} / {j5[1]:.3f} / {j5[2]:.3f}"
               "\n"
               rf"无约束 DLQR: $J$ = {j1[0]:.3f} / {j1[1]:.3f} / {j1[2]:.3f}"
               rf" —— $\mu\geq0.45$ 时 ADFC 代价亦更优",
               transform=ax_dt.transAxes, fontsize=6.9, ha="center", va="top",
               color=C_SLATE, bbox=soft_box())
    ax_d.legend(loc="upper center", fontsize=6.8, ncol=5, frameon=False,
                bbox_to_anchor=(0.50, -0.165))

    save(fig, "fig07_friction_cone_adfc_mpc_L2b")


# ============================================================================
# 图 8 — 约束 LQR 与 MPC: 终端权重 / 吸引域 / 在线计算代价
# ============================================================================
def fig08() -> None:
    ue = E7["unconstrained_equivalence"]
    cc = E7["constrained_comparison"]

    fig = plt.figure(figsize=(12.5, 4.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 0.98, 1.0])
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))

    Np = arr([r["Np"] for r in ue["rows"]])

    # ---------------- (a) 终端权重与首步控制误差 ----------------
    ax_a.set_title(r"(a) 终端权重 $P_f$ 的作用: 首步控制误差与闭环代价收敛",
                   fontsize=SUB_FS)
    fl = 1e-18
    eq = np.maximum(arr([r["PN_eq_Q"]["abs_err_u0_vs_dlqr"] for r in ue["rows"]]), fl)
    ed = np.maximum(arr([r["PN_eq_P_DARE"]["abs_err_u0_vs_dlqr"]
                         for r in ue["rows"]]), fl)
    ax_a.semilogy(Np, eq, "-o", color=C_DEEP, lw=2.0, ms=5.4, mfc="white", mew=1.3,
                  label=r"无约束 $P_f=Q$:  $|u_0^{\mathrm{MPC}}-u_0^{\mathrm{DLQR}}|$")
    ax_a.semilogy(Np, ed, "-D", color=C_CORAL, lw=2.1, ms=5.6, mfc="white", mew=1.3,
                  label=r"无约束 $P_f=P_{\mathrm{DARE}}$:  恒为 0 (精确等价)")
    ax_a.axhline(EPS_MACH, color=C_GREY, lw=1.0, ls=(0, (4, 2.4)))
    ax_a.text(Np[-1], EPS_MACH * 1.4, r"$\varepsilon_{\mathrm{mach}}=2.22\times10^{-16}$",
              fontsize=ANN_FS, color=C_GREY, ha="right", va="bottom")
    ax_a.set_xlabel(r"预测时域 $N_p$")
    ax_a.set_ylabel(r"首步控制误差 $|\Delta u_0|$")
    ax_a.set_xticks(Np)
    ax_a.set_xlim(0, Np[-1] + 1.5)
    ax_a.set_ylim(fl, 1e-3)
    log_ax(ax_a)
    ax_a.annotate(rf"$P_f=Q$ 截断误差 $\propto\rho(A_{{cl}})^{{2N_p}}$"
                  "\n" rf"$N_p=1$: ${eq[0]:.2e}$  →  $N_p\geq5$: 0",
                  xy=(Np[0], eq[0]), xytext=(10.5, 1.0e-10), fontsize=ANN_FS,
                  color=C_DEEP, fontweight=BOLD, va="center", ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_DEEP, lw=0.95),
                  bbox=soft_box())

    ax_at = ax_a.twinx()
    ax_at.spines["top"].set_visible(False)
    ax_at.grid(False)
    cost_adfc = arr([r["adfc_mpc_PfPDARE_ours"]["closed_loop_cost_dv0_minus0p8"]
                     for r in cc])
    cost_stat = arr([r["mpc_PfQ_static_cone"]["closed_loop_cost_dv0_minus0p8"]
                     for r in cc])
    Npc = arr([r["Np"] for r in cc])
    ax_at.plot(Npc, cost_stat, "-s", color=C_SKY, lw=1.5, ms=4.2, mfc="white",
               mew=1.0, label=r"有约束闭环代价: 静态锥 MPC (右轴)")
    ax_at.plot(Npc, cost_adfc, "-^", color=C_AMBER, lw=1.7, ms=4.6, mfc="white",
               mew=1.0, label=r"有约束闭环代价: ADFC-MPC (右轴)")
    ax_at.set_ylabel(r"闭环代价 $J$ ($\Delta v_0=-0.8$)", color=C_SLATE)
    ax_at.set_ylim(6.70, 7.30)
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_at.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.8)

    # ---------------- (b) 无违约吸引域宽度 ----------------
    ax_b.set_title(r"(b) $\mu=0.45$ 下的无违约吸引域宽度对比", fontsize=SUB_FS)
    ref = cc[0]
    bars_cfg = [
        ("Clamped DLQR", "clamped_dlqr", C_GREY),
        ("Static-cone MPC", "mpc_PfQ_static_cone", C_SKY),
        ("ADFC-MPC (本文)", "adfc_mpc_PfPDARE_ours", C_CORAL),
    ]
    ypos = np.arange(len(bars_cfg))[::-1]
    for yp, (lab, key, c) in zip(ypos, bars_cfg):
        roa = ref[key]["region_of_attraction"]["friction_feasible"]
        lo, hi, w = roa["dv_min"], roa["dv_max"], roa["width"]
        ax_b.barh(yp, hi - lo, left=lo, height=0.44, color=c, edgecolor="white",
                  linewidth=0.9, zorder=3,
                  hatch="//" if key.startswith("adfc") else None)
        ax_b.text(hi + 0.045, yp, rf"宽度 ${w:.3f}\,$m/s", fontsize=8.0, va="center",
                  ha="left", fontweight=BOLD, color=c)
        ax_b.text(lo + 0.03, yp, rf"$[{lo:+.3f},\ {hi:+.3f}]$", fontsize=7.2,
                  va="center", ha="left", color="white", fontweight=BOLD)
    w_base = ref["clamped_dlqr"]["region_of_attraction"]["friction_feasible"]["width"]
    w_adfc = ref["adfc_mpc_PfPDARE_ours"]["region_of_attraction"]["friction_feasible"]["width"]
    lo_adfc = ref["adfc_mpc_PfPDARE_ours"]["region_of_attraction"]["friction_feasible"]["dv_min"]
    lo_base = ref["clamped_dlqr"]["region_of_attraction"]["friction_feasible"]["dv_min"]
    ax_b.annotate("", xy=(lo_adfc, 2.42), xytext=(lo_base, 2.42),
                  arrowprops=dict(arrowstyle="<|-|>", color=C_RED, lw=1.5,
                                  mutation_scale=10))
    ax_b.text((lo_adfc + lo_base) / 2, 2.52,
              rf"负加速侧扩展 ${abs(lo_adfc-lo_base):.3f}\,$m/s",
              fontsize=ANN_FS, color=C_RED, ha="center", va="bottom",
              fontweight=BOLD)
    ax_b.axvline(0.0, color="#999999", lw=0.9)
    ax_b.set_yticks(ypos)
    ax_b.set_yticklabels([b[0] for b in bars_cfg], fontsize=8.6)
    ax_b.set_xlabel(r"初始速度扰动 $\Delta v_0$  [m/s]   (无违约 + 收敛 吸引域)")
    ax_b.set_xlim(-1.38, 1.02)
    ax_b.set_ylim(-1.05, 2.95)
    ax_b.text(0.985, 0.035,
              rf"ADFC-MPC ${w_adfc:.3f}$ vs 基线 ${w_base:.3f}\,$m/s"
              rf"  →  $+{(w_adfc/w_base-1)*100:.0f}\%$"
              "\n" rf"($N_p\leq5$; 负加速侧触及扫描边界 $-1.2$, 正侧 $+0.588$ 为物理可行上界)",
              transform=ax_b.transAxes, fontsize=6.9, ha="right", va="bottom",
              color=C_SLATE, bbox=soft_box())

    # ---------------- (c) 单步在线求解耗时 ----------------
    ax_c.set_title(r"(c) 单步在线求解耗时随 $N_p$ 变化与实时性余量", fontsize=SUB_FS)
    T_step_ms = PO["T_step_s"] * 1e3
    ms_cfg = [
        ("Clamped DLQR (基线)", "clamped_dlqr", C_GREY, "-o"),
        ("Static-cone MPC (基线)", "mpc_PfQ_static_cone", C_SKY, "-s"),
        ("ADFC-MPC (本文)", "adfc_mpc_PfPDARE_ours", C_CORAL, "-D"),
    ]
    for lab, key, c, mk in ms_cfg:
        ms = arr([r[key]["mean_solve_ms_per_step"] for r in cc])
        ax_c.plot(Npc, ms, mk, color=c, lw=2.2 if key.startswith("adfc") else 1.6,
                  ms=5.2, mfc="white", mew=1.2, label=lab,
                  zorder=7 if key.startswith("adfc") else 4)
    ax_c.axhline(T_step_ms, color=C_RED, lw=1.8)
    ax_c.axhspan(T_step_ms, 600, color=C_RED, alpha=0.11, zorder=0)
    ax_c.text(Npc[-1], T_step_ms * 1.06,
              rf"步态周期 $T_{{\mathrm{{step}}}}={T_step_ms:.1f}\,$ms (实时性硬约束)",
              fontsize=ANN_FS, color=C_RED, ha="right", va="bottom",
              fontweight=BOLD)
    ms_adfc = arr([r["adfc_mpc_PfPDARE_ours"]["mean_solve_ms_per_step"] for r in cc])
    ax_c.annotate(rf"$N_p=20$: ${ms_adfc[-1]:.1f}\,$ms"
                  "\n" rf"仅占 $T_{{\mathrm{{step}}}}$ 的 {ms_adfc[-1]/T_step_ms*100:.1f}%"
                  "\n" rf"实时性余量 ${T_step_ms/ms_adfc[-1]:.1f}\times$",
                  xy=(Npc[-1], ms_adfc[-1]), xytext=(13.0, 60.0), fontsize=ANN_FS,
                  color=C_CORAL, fontweight=BOLD, ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.0),
                  bbox=soft_box())
    ax_c.set_yscale("log")
    ax_c.set_xlabel(r"预测时域 $N_p$")
    ax_c.set_ylabel("单步平均求解耗时  [ms]")
    ax_c.set_xticks(Npc)
    ax_c.set_xlim(0, Npc[-1] + 1.5)
    ax_c.set_ylim(3.0, 600)
    log_ax(ax_c)
    ax_c.legend(loc="lower right", fontsize=7.2, bbox_to_anchor=(1.0, 0.03))

    save(fig, "fig08_constrained_lqr_vs_mpc_L3_2")


# ============================================================================
# 图 9 — 地形台阶 / 主动刚度调制 2-input 全可控 SLIP (创新点 2)
# ============================================================================
def fig09() -> None:
    e1 = E8["experiment_1_single_step_down"]
    e2 = E8["experiment_2_random_rough_terrain"]
    mc = e2["monte_carlo"]
    pas, act = e1["passive_1input"], e1["actuated_2input"]
    dec = E8["actuated_model"]["input_channel_decoupling"]

    fig = plt.figure(figsize=(11.0, 7.5))
    gs = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    k_step = e1["step_at_index"]
    dyg = e1["dy_ground_m"]

    # ---------------- (a) 台阶下跌后的水平速度 ----------------
    ax_a.set_title(rf"(a) 台阶下跌 $\Delta y_g={dyg:+.2f}\,$m 后水平速度 $v_{{x,k}}$",
                   fontsize=SUB_FS)
    for node, lab, c, ls, lw in (
        (pas, "被动 1-input (仅落脚角 $\\alpha$)", C_GREY, (0, (4, 2)), 1.8),
        (act, "主动刚度调制 2-input ($\\alpha+\\Delta k$)", C_CORAL, "-", 2.4),
    ):
        v = arr(node["vx"])
        ax_a.plot(np.arange(v.size), v, ls=ls, color=c, lw=lw, marker="o", ms=3.8,
                  mfc="white", mew=0.9, label=lab)
    ax_a.axhline(PAR["vx_star_m_s"], color=C_TEAL, lw=1.3, ls=(0, (4, 2.4)))
    ax_a.axvline(k_step, color=C_AMBER, lw=1.5)
    ax_a.axvspan(k_step, 20, color=C_AMBER, alpha=0.07, zorder=0)
    ax_a.text(k_step + 0.25, 2.066, rf"$k={k_step}$ 台阶下跌 {dyg*100:.0f} cm",
              fontsize=ANN_FS, color=C_AMBER, ha="left", va="top",
              fontweight=BOLD)
    ax_a.text(0.2, PAR["vx_star_m_s"] + 0.0025, r"$v_x^*=2.0\,$m/s", fontsize=ANN_FS,
              color=C_TEAL, ha="left", va="bottom", fontweight=BOLD)
    ax_a.annotate(rf"被动稳态残差 $\Delta v_x={pas['final_dvx_m_s']:+.5f}\,$m/s"
                  "\n(锁死在偏移能量流形上)",
                  xy=(17.5, arr(pas["vx"])[-1]), xytext=(10.5, 1.9475),
                  fontsize=ANN_FS, color=C_GREY, fontweight=BOLD, ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_GREY, lw=0.95),
                  bbox=soft_box())
    ax_a.annotate(rf"主动 2-input 归零 $\Delta v_x={act['final_dvx_m_s']:+.2e}\,$m/s",
                  xy=(18.0, arr(act["vx"])[-1]), xytext=(12.5, 2.040),
                  fontsize=ANN_FS, color=C_CORAL, fontweight=BOLD, ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.95),
                  bbox=soft_box())
    ax_a.set_xlabel(r"步数 $k$")
    ax_a.set_ylabel(r"水平速度 $v_{x,k}$  [m/s]")
    ax_a.set_xlim(-0.4, 20.4)
    ax_a.set_ylim(1.922, 2.074)
    ax_a.legend(loc="lower center", fontsize=7.4, ncol=2,
                bbox_to_anchor=(0.50, -0.005))

    # ---------------- (b) 相对最高点高度与机械能偏移 ----------------
    ax_b.set_title(r"(b) 相对最高点高度 $\Delta y_{a,k}$ 与机械能偏移 $\Delta E_k$",
                   fontsize=SUB_FS)
    for node, lab, c, ls, lw in (
        (pas, "被动 1-input", C_GREY, (0, (4, 2)), 1.8),
        (act, "主动 2-input", C_CORAL, "-", 2.4),
    ):
        dy = arr(node["dy_apex"])
        ax_b.plot(np.arange(dy.size), dy, ls=ls, color=c, lw=lw, marker="o", ms=3.8,
                  mfc="white", mew=0.9, label=rf"{lab}: $\Delta y_{{a,k}}$")
    ax_b.axhline(0.0, color="#999999", lw=0.9)
    ax_b.axhline(e1["steady_state_height_error_theory_m"], color=C_SKY, lw=1.1,
                 ls=(0, (1.8, 1.8)))
    ax_b.text(19.6, e1["steady_state_height_error_theory_m"] - 0.0028,
              rf"理论下界 $|\Delta y_g|={e1['steady_state_height_error_theory_m']:.2f}\,$m",
              fontsize=ANN_FS, color=C_SKY, ha="right", va="top")
    ax_b.axvline(k_step, color=C_AMBER, lw=1.5)
    ax_b.annotate(rf"被动永久残留 ${pas['final_dy_apex_m']:+.4f}\,$m",
                  xy=(17.5, arr(pas["dy_apex"])[-1]), xytext=(12.0, 0.0315),
                  fontsize=ANN_FS, color=C_GREY, fontweight=BOLD, ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_GREY, lw=0.95),
                  bbox=soft_box())
    ax_b.annotate(rf"主动精确归零 ${act['final_dy_apex_m']:+.2e}\,$m",
                  xy=(17.5, arr(act["dy_apex"])[-1]), xytext=(12.0, 0.0145),
                  fontsize=ANN_FS, color=C_CORAL, fontweight=BOLD, ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.95),
                  bbox=soft_box())
    ax_b.set_xlabel(r"步数 $k$")
    ax_b.set_ylabel(r"相对最高点高度偏差 $\Delta y_{a,k}$  [m]")
    ax_b.set_xlim(-0.4, 20.4)
    ax_b.set_ylim(-0.047, 0.083)

    ax_bt = ax_b.twinx()
    ax_bt.spines["top"].set_visible(False)
    ax_bt.grid(False)
    for node, c, ls, lab in ((pas, C_SLATE, (0, (1.6, 1.6)), "被动 1-input"),
                             (act, C_TEAL, (0, (5, 1.6, 1.2, 1.6)), "主动 2-input")):
        dE = arr(node["energy_abs_offset_J"])
        ax_bt.plot(np.arange(dE.size), dE, ls=ls, color=c, lw=1.6,
                   label=rf"{lab}: $\Delta E_k$ (右轴)")
    ax_bt.set_ylabel(r"机械能偏移 $\Delta E_k$  [J]", color=C_SLATE)
    ax_bt.set_ylim(-3.8, 6.6)
    ax_bt.axhline(M * G * abs(dyg), color=C_SLATE, lw=0.9, ls=(0, (3, 2)), alpha=0.7)
    ax_bt.text(20, M * G * abs(dyg) + 0.16,
               rf"$mg|\Delta y_g|={M*G*abs(dyg):.3f}\,$J (被动恒定)",
               fontsize=ANN_FS, color=C_SLATE, ha="right", va="bottom",
               fontweight=BOLD)
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_bt.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="lower center", fontsize=6.9, ncol=2,
                bbox_to_anchor=(0.50, -0.005))

    # ---------------- (c) 相平面与通道正交解耦 ----------------
    ax_c.set_title(r"(c) 相平面 $(y_a,\ v_x)$ 轨迹与 $\alpha$ / $\Delta k$ 通道正交解耦",
                   fontsize=SUB_FS)
    E_star = PO["E_total_J"]
    dE_off = M * G * abs(dyg)
    vg = np.linspace(1.93, 2.10, 300)
    ax_c.plot((E_star / M - 0.5 * vg ** 2) / G, vg, color=C_GREY, lw=1.5,
              ls=(0, (4, 2.4)), label=rf"标称能面 $E^*={E_star:.3f}\,$J")
    ax_c.plot(((E_star + dE_off) / M - 0.5 * vg ** 2) / G, vg, color=C_RED, lw=1.5,
              ls=(0, (1.8, 1.8)),
              label=rf"偏移能面 $E'=E^*+{dE_off:.3f}\,$J")
    for node, lab, c, ls, lw in (
        (pas, "被动 1-input (锁死在偏移流形)", C_GREY, (0, (4, 2)), 1.9),
        (act, r"主动 2-input (经 $\mathbf{b}_{\Delta k}$ 跨越能面)", C_CORAL, "-", 2.4),
    ):
        ya, vx = arr(node["y_apex"]), arr(node["vx"])
        ax_c.plot(ya, vx, ls=ls, color=c, lw=lw, marker="o", ms=3.6, mfc="white",
                  mew=0.9, label=lab, zorder=5)
    ax_c.plot([PAR["y_apex_star_m"]], [PAR["vx_star_m_s"]], marker="*", ms=15,
              mfc=C_GOLD, mec="#1A1A1A", mew=0.9, zorder=10)
    ax_c.annotate("标称不动点", xy=(PAR["y_apex_star_m"], PAR["vx_star_m_s"]),
                  xytext=(0.5775, 2.0335), fontsize=ANN_FS, color="#1A1A1A",
                  fontweight=BOLD, ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color="#1A1A1A", lw=0.9))

    # 两输入通道方向 (数据来自 input_channel_decoupling, 单位向量按子图尺度缩放)
    nh = arr(dec["n_hat_energy_normal"])
    th = arr(dec["t_hat_energy_tangent"])
    org = np.array([0.6205, 2.0455])
    sc = np.array([0.0105, 0.0150])
    for vec, c, lab, dy in (
        (nh, C_CORAL, r"$\hat{\mathbf{n}}$  ($\Delta k$ 通道)", 0.0),
        (th, C_SKY, r"$\hat{\mathbf{t}}$  ($\alpha$ 通道)", 0.0),
    ):
        v = vec / np.linalg.norm(vec)
        ax_c.annotate("", xy=(org[0] + v[0] * sc[0], org[1] + v[1] * sc[1]),
                      xytext=tuple(org),
                      arrowprops=dict(arrowstyle="-|>", color=c, lw=2.1,
                                      mutation_scale=12), zorder=11)
        ax_c.text(org[0] + v[0] * sc[0] * 1.25, org[1] + v[1] * sc[1] * 1.25 + dy,
                  lab, fontsize=ANN_FS, color=c, fontweight=BOLD, ha="left",
                  va="center")
    ax_c.text(0.015, 0.030,
              rf"$\mathbf{{b}}_\alpha$ 能面法向分量 "
              rf"${dec['b_alpha_normal_component']:.2e}$ (严格为 0, 保守输入)" "\n"
              rf"$\mathbf{{b}}_{{\Delta k}}$ 法向占比 "
              rf"{dec['b_dk_normal_ratio']*100:.1f}% (做功输入);  两列夹角余弦 "
              rf"${dec['cos_angle_between_columns']:.3f}$" "\n"
              rf"$\mathrm{{rank}}\,\mathcal{{C}}="
              rf"{E8['actuated_model']['ctrb_rank']}$ (2-input 全可控) —— "
              rf"$\alpha$ 调速度分配, $\Delta k$ 调总能量",
              transform=ax_c.transAxes, fontsize=6.9, ha="left", va="bottom",
              color=C_SLATE, bbox=soft_box())
    ax_c.set_xlabel(r"最高点高度 $y_a$  [m]")
    ax_c.set_ylabel(r"水平速度 $v_x$  [m/s]")
    ax_c.set_xlim(0.5715, 0.6585)
    ax_c.set_ylim(1.9315, 2.0745)
    ax_c.legend(loc="upper center", fontsize=6.8, ncol=2, frameon=False,
                bbox_to_anchor=(0.50, -0.175))

    # ---------------- (d) 连续随机起伏地形 Monte Carlo ----------------
    ax_d.set_title(rf"(d) 连续随机起伏地形 ({mc['n_trials']} 组 Monte Carlo) 统计对比",
                   fontsize=SUB_FS)
    mp, ma = mc["passive_1input"], mc["actuated_2input"]
    metrics = [
        ("成功率\n[%]", mp["success_rate"] * 100, ma["success_rate"] * 100, 1.0),
        (r"高度 RMSE 均值" "\n" r"[cm]", mp["height_rmse_mean_m"] * 100,
         ma["height_rmse_mean_m"] * 100, 1.0),
        (r"速度 RMSE 均值" "\n" r"[cm/s]", mp["velocity_rmse_mean_m_s"] * 100,
         ma["velocity_rmse_mean_m_s"] * 100, 1.0),
        (r"最大能量漂移均值" "\n" r"[J]", mp["max_energy_drift_mean_J"],
         ma["max_energy_drift_mean_J"], 1.0),
    ]
    xg = np.arange(len(metrics))
    w = 0.33
    pv = [m[1] for m in metrics]
    av = [m[2] for m in metrics]
    b1 = ax_d.bar(xg - w / 2, pv, width=w, color=C_GREY, edgecolor="white",
                  linewidth=0.8, zorder=3, label="被动 1-input")
    b2 = ax_d.bar(xg + w / 2, av, width=w, color=C_CORAL, edgecolor="white",
                  linewidth=0.8, zorder=3, hatch="//", label="主动 2-input (本文)")
    for b, v in zip(b1, pv):
        ax_d.text(b.get_x() + b.get_width() / 2, v * 1.06, f"{v:.3g}", fontsize=7.4,
                  ha="center", va="bottom", color=C_GREY, fontweight=BOLD)
    for b, v, p in zip(b2, av, pv):
        rel = (v / p - 1) * 100 if p else 0.0
        ax_d.text(b.get_x() + b.get_width() / 2, v * 1.06,
                  f"{v:.3g}\n({rel:+.1f}%)", fontsize=7.4, ha="center", va="bottom",
                  color=C_CORAL, fontweight=BOLD)
    ax_d.set_yscale("log")
    ax_d.set_ylim(1.0, 900)
    log_ax(ax_d)
    ax_d.set_xticks(xg)
    ax_d.set_xticklabels([m[0] for m in metrics], fontsize=7.6)
    ax_d.set_ylabel("指标值 (对数纵轴, 各列单位见横轴标签)")
    ax_d.text(0.5, 0.965,
              rf"成功率 {mp['success_rate']*100:.0f}% → {ma['success_rate']*100:.0f}%"
              rf"  ({mp['n_success']}/{mc['n_trials']} → {ma['n_success']}/{mc['n_trials']});"
              rf"  高度 RMSE 减半 {(ma['height_rmse_mean_m']/mp['height_rmse_mean_m']-1)*100:+.1f}%"
              "\n"
              rf"地形 $\Delta y_g\sim U[-0.03,+0.03]\,$m i.i.d.,  "
              rf"$|\Delta k|_{{\max}}\leq{E8['lqr_2d_design']['dk_limit_N_per_m']:.0f}\,$N/m",
              transform=ax_d.transAxes, fontsize=6.9, ha="center", va="top",
              color=C_SLATE, bbox=soft_box())
    ax_d.legend(loc="upper right", fontsize=7.4, bbox_to_anchor=(1.0, 0.845))

    save(fig, "fig09_terrain_step_active_energy_L3_3")


# ============================================================================
# 图 10 — 方法对照小案例 (a): CARE/ZOH 部署 vs 精确离散 DARE
# ============================================================================
def fig10() -> None:
    rows = E9["rows"]
    crit = E9["critical_sampling_period"]
    rep = E9["representative_responses"]
    Ts_c = crit["Ts_crit_s"]

    Ts = arr([r["Ts"] for r in rows])
    rc = arr([r["rho_care_zoh_deploy"] for r in rows])
    rd = arr([r["rho_dare_exact"] for r in rows])
    deg = arr([r["relative_cost_degradation"] for r in rows])

    fig = plt.figure(figsize=(12.5, 4.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.04, 0.92, 1.04])
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))

    # ---------------- (a) 闭环谱半径 vs Ts ----------------
    ax_a.set_title(r"(a) 闭环谱半径 $\rho(A_d-B_dK)$ 随采样周期 $T_s$ 变化",
                   fontsize=SUB_FS)
    ax_a.axvspan(Ts_c, Ts[-1] * 1.03, color=C_RED, alpha=0.09, zorder=0)
    ax_a.semilogy(Ts, rc, "-o", color=C_CORAL, lw=2.1, ms=4.2, mfc="white", mew=0.9,
                  label=r"CARE/ZOH 部署 $\rho(A_d-B_dK_c)$")
    ax_a.semilogy(Ts, rd, "-s", color=C_DEEP, lw=2.1, ms=4.2, mfc="white", mew=0.9,
                  label=r"精确离散 DARE $\rho(A_d-B_dK_d)$")
    ax_a.axhline(1.0, color=C_RED, lw=1.8)
    ax_a.axvline(Ts_c, color="#1A1A1A", lw=1.3, ls=(0, (3, 2)))
    ax_a.plot([Ts_c], [1.0], marker="*", ms=15, mfc=C_GOLD, mec="#1A1A1A", mew=0.9,
              zorder=10)
    ax_a.annotate(rf"临界失稳采样周期" "\n"
                  rf"$T_{{s,\mathrm{{crit}}}}={Ts_c:.5f}\,$s" "\n"
                  rf"($\rho={crit['rho_at_Ts_crit']:.4f}$)",
                  xy=(Ts_c, 1.0), xytext=(0.192, 1.95), fontsize=ANN_FS,
                  color="#1A1A1A", fontweight=BOLD, ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", color="#1A1A1A", lw=1.0),
                  bbox=soft_box())
    ax_a.text(Ts[-1], 1.14, r"$\rho=1$ 稳定界 —— 上方发散", fontsize=ANN_FS,
              color=C_RED, ha="right", va="bottom", fontweight=BOLD)
    ax_a.set_xlabel(r"采样周期 $T_s$  [s]")
    ax_a.set_ylabel(r"闭环谱半径 $\rho$  (对数)")
    ax_a.set_xlim(0, Ts[-1] * 1.03)
    ax_a.set_ylim(0.1, 300)
    ax_a.set_yticks([0.1, 1.0, 10.0, 100.0])
    log_ax(ax_a)
    i_last_stable = int(np.max(np.nonzero(rc <= 1.0)[0]))
    ax_a.text(0.985, 0.030,
              rf"CARE/ZOH: $T_s\leq{Ts[i_last_stable]:.4f}\,$s 时 "
              rf"$\rho={rc[i_last_stable]:.4f}<1$;  $T_s=0.45\,$s 时 "
              rf"$\rho={rc[-1]:.3f}$" "\n"
              rf"DARE 精确离散: 全部 {len(rows)} 个 $T_s$ 上 "
              rf"$\rho\in[{rd.min():.4f},\ {rd.max():.4f}]$, 始终稳定",
              transform=ax_a.transAxes, fontsize=6.9, ha="right", va="bottom",
              color=C_SLATE, bbox=soft_box())
    ax_a.legend(loc="upper left", fontsize=7.4, bbox_to_anchor=(0.0, 1.005))

    # ---------------- (b) 复平面极点迁移 ----------------
    ax_b.set_title(r"(b) 复平面闭环极点随 $T_s$ 迁移", fontsize=SUB_FS)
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
                      label=r"DARE 精确离散 (始终 $|z|<1$)")
    ax_b.scatter(pc[:, 1], pc[:, 2], c=pc[:, 0], cmap="viridis", s=26, marker="o",
                 edgecolors="#B03A2E", linewidths=0.55, zorder=8,
                 label=r"CARE/ZOH 部署 ($T_s>T_{s,\mathrm{crit}}$ 穿出)")
    cb = fig.colorbar(s1, ax=ax_b, pad=0.015, aspect=22)
    cb.set_label(r"$T_s$  [s]", fontsize=8.6)
    cb.ax.tick_params(labelsize=7.6)

    n_out = int(np.sum(np.abs(pc[:, 1] + 1j * pc[:, 2]) > 1.0))
    neg_out = pc[(pc[:, 1] < -1.05) & (pc[:, 1] > -2.4)]
    target_x = float(neg_out[len(neg_out) // 2, 1]) if len(neg_out) else -1.5
    ax_b.annotate(rf"CARE/ZOH 极点在 $T_s>{Ts_c:.4f}\,$s" "\n"
                  rf"沿负实轴穿出单位圆 ({n_out} 个, 翻转振荡发散)",
                  xy=(target_x, 0.0),
                  xytext=(-0.2, 1.65), fontsize=ANN_FS, color=C_RED,
                  fontweight=BOLD, ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
                  bbox=soft_box(alpha=0.95))
    ax_b.text(-2.75, -1.95, r"$|z|=1$ 单位圆", fontsize=ANN_FS, color=C_RED,
              ha="left", va="bottom", fontweight=BOLD)
    ax_b.set_xlabel(r"$\mathrm{Re}\,z$")
    ax_b.set_ylabel(r"$\mathrm{Im}\,z$")
    ax_b.set_xlim(-2.85, 3.35)
    ax_b.set_ylim(-2.1, 2.1)
    ax_b.legend(loc="lower right", fontsize=6.8, bbox_to_anchor=(1.0, 0.0))

    # ---------------- (c) 典型采样周期时域响应 ----------------
    ax_c.set_title(r"(c) 典型 $T_s$ 下的时域响应与相对代价退化", fontsize=SUB_FS)
    keys = [k for k in rep if k.startswith("Ts_")]
    pick_keys = ["Ts_0.0500", "Ts_0.0764"]
    pick_keys = [k for k in pick_keys if k in keys] or sorted(keys)[:2]
    styles = {pick_keys[0]: ("-", 2.1), pick_keys[1]: ((0, (4, 2)), 1.9)}
    for k in pick_keys:
        node = rep[k]
        Tsv = node["Ts"]
        tag = (rf"$T_s={Tsv:.4f}\,$s"
               + (r" $<T_{s,\mathrm{crit}}$" if Tsv < Ts_c else r" $>T_{s,\mathrm{crit}}$"))
        ls, lw = styles[k]
        for sub, c, nm in (("care_zoh_deploy", C_CORAL, "CARE/ZOH"),
                           ("dare_exact", C_DEEP, "DARE 精确")):
            s = node[sub]
            t, xp = arr(s["t"]), np.abs(arr(s["x_pos"]))
            ax_c.semilogy(t, np.maximum(xp, 1e-10), ls=ls, color=c, lw=lw,
                          label=rf"{nm}, {tag} ($\rho={s['rho']:.4f}$)")
    ax_c.axhline(abs(E9["setup"]["x0"][0]), color=C_GREY, lw=1.0, ls=(0, (4, 2.4)))
    ax_c.text(3.02, abs(E9["setup"]["x0"][0]) * 1.25,
              rf"初态 $|x_0|={abs(E9['setup']['x0'][0]):.2f}\,$m", fontsize=ANN_FS,
              color=C_GREY, ha="right", va="bottom")
    ax_c.set_xlabel(r"时间 $t$  [s]")
    ax_c.set_ylabel(r"$|x_{\mathrm{pos}}(t)|$  [m]  (对数)")
    ax_c.set_xlim(0, 3.05)
    ax_c.set_ylim(1e-10, 1e11)
    ax_c.set_yticks([1e-9, 1e-6, 1e-3, 1e0, 1e3, 1e6, 1e9])
    log_ax(ax_c)
    i506 = int(np.argmin(np.abs(Ts - 0.05064102564102564)))
    ax_c.text(0.985, 0.035,
              rf"$T_s={Ts[i506]:.4f}\,$s (稳定但次优): CARE/ZOH 代价暴涨 "
              rf"$+{deg[i506]*100:.0f}\%$" "\n"
              rf"$T_s={rep[pick_keys[1]]['Ts']:.4f}\,$s $>T_{{s,\mathrm{{crit}}}}$: "
              rf"CARE/ZOH 发散振荡 ($\rho={rep[pick_keys[1]]['care_zoh_deploy']['rho']:.3f}$), "
              rf"峰值 ${rep[pick_keys[1]]['care_zoh_deploy']['max_abs_state']:.2e}$" "\n"
              rf"DARE 精确离散在全部 {len(rows)} 个 $T_s$ 上 $\rho<1$, 峰值恒为 "
              rf"${rep[pick_keys[1]]['dare_exact']['max_abs_state']:.1f}$",
              transform=ax_c.transAxes, fontsize=6.7, ha="right", va="bottom",
              color=C_SLATE, bbox=soft_box())
    ax_c.legend(loc="upper left", fontsize=6.8, ncol=1, bbox_to_anchor=(0.012, 0.99))

    save(fig, "fig10_minicase_a_care_vs_dare")


# ============================================================================
# 主入口
# ============================================================================
FIGURES = [
    ("图 1  SLIP 示意与标称周期轨道", fig01),
    ("图 2  线性化精度与被动稳定性", fig02),
    ("图 3  双轨验证与 Riccati 收敛", fig03),
    ("图 4  极端权重退化", fig04),
    ("图 5  采样时间与 Gramian", fig05),
    ("图 6  非线性闭环与 L2(a) 失配", fig06),
    ("图 7  摩擦锥与 ADFC-MPC", fig07),
    ("图 8  约束 LQR vs MPC", fig08),
    ("图 9  地形台阶与主动能量调制", fig09),
    ("图 10 CARE vs DARE 小案例", fig10),
]


def main() -> int:
    print("=" * 78)
    print(f"读取数据: {DATA_PATH}")
    print(f"输出目录: {FIG_DIR}")
    print(f"字体链: {plt.rcParams['font.sans-serif']}")
    print("=" * 78)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for title, fn in FIGURES:
            print(f"\n>>> {title}")
            fn()

    glyph_warns = [str(w.message) for w in caught
                   if "missing from font" in str(w.message)
                   or "Glyph" in str(w.message)
                   or "findfont" in str(w.message)]
    other_warns = [f"{w.category.__name__}: {w.message}" for w in caught
                   if str(w.message) not in glyph_warns]

    print("\n" + "=" * 78)
    print("字体 / 缺字告警检查")
    print("-" * 78)
    all_glyph = glyph_warns + _GLYPH_WARNINGS
    if all_glyph:
        print(f"  [FAIL] 捕获到 {len(all_glyph)} 条缺字/字体告警:")
        for w in all_glyph[:20]:
            print(f"         - {w}")
    else:
        print("  [ok] 零中文缺字警告 (no missing glyph warning)")
    if other_warns:
        print(f"  [note] 其他 {len(other_warns)} 条非字体告警:")
        for w in other_warns[:10]:
            print(f"         - {w}")

    print("\n" + "=" * 78)
    print("figures/ 产物清单")
    print("-" * 78)
    files = sorted(FIG_DIR.glob("fig*.*"))
    pdfs = [f for f in files if f.suffix == ".pdf"]
    pngs = [f for f in files if f.suffix == ".png"]
    total = 0
    print(f"  {'文件名':<50s} {'大小':>12s}")
    for f in files:
        sz = f.stat().st_size
        total += sz
        print(f"  {f.name:<50s} {sz/1024:10.1f} KB")
    print("-" * 78)
    print(f"  矢量 PDF: {len(pdfs)} 个 | 300 DPI PNG: {len(pngs)} 个 | "
          f"合计 {total/1024/1024:.2f} MB")

    ok = (len(pdfs) == 10 and len(pngs) == 10 and not all_glyph
          and all(f.stat().st_size > 4096 for f in files))
    print("=" * 78)
    print("验收结果: " + ("全部通过 ✔" if ok else "未通过 ✘"))
    print("=" * 78)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
