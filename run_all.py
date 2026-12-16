"""一键运行：符号推导、全部实验、出图、单元测试，以及第二套实现的交叉验证、方法对照与 MuJoCo 仿真。

    python run_all.py                 全部步骤
    python run_all.py --list          列出步骤
    python run_all.py --only exp fig  只运行指定步骤
    python run_all.py --skip mujoco   跳过指定步骤
"""
import argparse
import importlib.util
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
STEPS = [
    ("sym", "SymPy 符号推导与检验", ["src/symbolic_derivation.py"], {}, None),
    ("exp", "全部实验（L1/L2/L3 与方法对照小案例 a）", ["src/experiments.py"], {}, None),
    ("fig", "图（中文）", ["scripts/plot_figures.py"], {}, None),
    ("fig_en", "图（英文）", ["scripts/plot_figures_en.py"], {}, None),
    ("test", "单元测试", ["-m", "pytest", "-q", "tests"], {}, None),
    ("cross", "第二套实现的交叉验证", ["extra/crosscheck.py"], {}, None),
    ("mc", "方法对照小案例 e：打靶、配点、伪谱", ["extra/method_compare.py"], {}, "casadi"),
    ("mujoco", "MuJoCo 仿真", ["extra/mujoco_hopper.py"], {}, "mujoco"),
    ("mujoco_fig", "MuJoCo 图（中文）", ["extra/mujoco_figs.py"], {}, None),
    ("mujoco_fig_en", "MuJoCo 图（英文）", ["extra/mujoco_figs.py"], {"FIG_LANG": "en"}, None),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--skip", nargs="*", default=[])
    a = ap.parse_args()
    if a.list:
        for key, desc, *_ in STEPS:
            print(f"{key:14s} {desc}")
        return 0
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    t_all, failed = time.time(), []
    for key, desc, args, extra_env, needs in STEPS:
        if (a.only and key not in a.only) or key in a.skip:
            continue
        if needs and importlib.util.find_spec(needs) is None:
            print(f"[skip] {key:14s} 需要另装 {needs}")
            continue
        t0 = time.time()
        r = subprocess.run([sys.executable, *args], cwd=ROOT, env={**env, **extra_env},
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        status = "ok" if r.returncode == 0 else "FAIL"
        print(f"[{status}] {key:14s} {desc}  ({time.time() - t0:.1f} s)", flush=True)
        if r.returncode:
            failed.append(key)
            print(r.stdout[-3000:], r.stderr[-3000:], sep="\n")
    print(f"完成，用时 {time.time() - t_all:.0f} s。结果在 data/ 与 figures/、figures_en/" + (f"；失败：{' '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
