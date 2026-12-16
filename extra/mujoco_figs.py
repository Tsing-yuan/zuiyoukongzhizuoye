"""MuJoCo 结果的两张图：figM1 冲击前后的截图条，figM2 冲击响应、能量模态与稳态偏差来源。
FIG_LANG=en 时出英文版（写到 figures_en/）。"""
import json

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from common import C, DATA, FIG_LANG, ROOT, TEXTW, save
from slip_lqr.sim import VX_REF

EN = FIG_LANG == "en"


def L(zh, en):
    return en if EN else zh


M = json.loads((DATA / "mujoco.json").read_text(encoding="utf-8"))

frames = sorted((ROOT / "figures" / "mujoco_frames").glob("f*.png"))
fig, ax = plt.subplots(1, len(frames), figsize=(TEXTW, 1.95))
for a, f in zip(ax, frames):
    a.imshow(np.asarray(Image.open(f))[40:440, 140:460])
    a.set_axis_off()
    a.set_title(rf"$t-t_{{\mathrm{{push}}}}={float(f.stem.split('_', 1)[1]):+.2f}$ s", fontsize=7.5)
fig.subplots_adjust(wspace=0.03, left=0, right=1, top=0.86, bottom=0)
save(fig, "figM1_mujoco_strip")

fig, ax = plt.subplots(1, 3, figsize=(TEXTW, 2.25))
pm, lq = M["push"], M["lqi"]
k = np.arange(len(pm["vx"])) - pm["push_at"]
ax[0].plot(k, pm["vx"], "s-", ms=3, color=C[0], label="LQR")
ax[0].plot(np.arange(len(lq["vx"])) - pm["push_at"], lq["vx"], "o-", ms=3, color=C[2], label=L("LQI（积分作用）", "LQI (integral action)"))
ax[0].axhline(VX_REF, ls="--", lw=.8, color="k")
ax[0].set(xlabel=L("冲击后的步数", "Strides after push"), ylabel=L("顶点速度 / (m/s)", "Apex speed / (m/s)"),
          title=L(rf"(a) 冲击 $+{pm['push_dv']:.1f}$ m/s", rf"(a) Push $+{pm['push_dv']:.1f}$ m/s"))
ax[0].legend(loc="lower right", fontsize=7)
ax[1].plot(np.arange(len(M["inject"]["y"])), M["inject"]["y"], "o-", ms=3, color=C[0], label=L("有能量注入", "with energy injection"))
ax[1].plot(np.arange(len(M["noinj"]["y"])), M["noinj"]["y"], "s-", ms=3, color=C[6], label=L("只调落脚点", "foot placement only"))
ax[1].plot([len(M["noinj"]["y"]) - 1], [M["noinj"]["y"][-1]], "x", color=C[6], ms=8, mew=2)
ax[1].set(xlabel=L("步数", "Stride"), ylabel=L("顶点高度 / m", "Apex height / m"), title=L("(b) 能量模态", "(b) Energy mode"))
ax[1].legend(loc="lower left", fontsize=7)
ab = M["ablation"]
legs = sorted((v for n, v in ab.items() if n == "base" or n.startswith("leg")), key=lambda v: v["m_leg"])
ax[2].plot([1000 * v["m_leg"] for v in legs], [v["dv_pct"] for v in legs], "o-", ms=4, color=C[0], label=L("改变腿与足质量", "leg + foot mass varied"))
ax[2].plot([1000 * ab["mu5"]["m_leg"]], [ab["mu5"]["dv_pct"]], "^", ms=6, color=C[6], label=L(r"$\mu=5$（基本不打滑）", r"$\mu=5$ (no sliding)"))
ax[2].plot([1000 * ab["stiff"]["m_leg"]], [ab["stiff"]["dv_pct"]], "D", ms=5, color=C[4], label=L(r"接触刚度 $\times4$", r"$4\times$ stiffer contact"))
ax[2].axhline(0, ls="--", lw=.8, color="k")
ax[2].set_xscale("log")
ax[2].set(xlabel=L("腿与足质量 / g", "Leg + foot mass / g"), ylabel=L("稳态速度偏差 / %", "Steady-state speed offset / %"),
          title=L("(c) 稳态偏差的来源", "(c) Source of the offset"))
ax[2].legend(loc="lower left", fontsize=6.5)
fig.tight_layout(w_pad=1.0)
save(fig, "figM2_mujoco_series")
