"""第二套实现（slip_lqr）在主线参数下重算周期轨道、线性化与 DARE，与主线结果（data/all_results.json）逐项比较。"""
import json

import numpy as np

from common import DATA, dump
from slip_lqr.lqr import dare_scalar_closed
from slip_lqr.model import grf
from slip_lqr.sim import design_weights, nominal

his = json.loads((DATA / "all_results.json").read_text(encoding="utf-8"))
po = his["exp1_periodic_orbit"]["periodic_orbit"]
lin = his["exp2_linearization_saltation_energy_mode"]["poincare_linearization"]
red = his["exp2_linearization_saltation_energy_mode"]["energy_manifold_1d_reduction"]
dare = his["exp3_dare_dual_track_shooting_nonlinear"]["dare_1d_reduced_slip"]

nom = nominal()
p, info = nom["p"], nom["info"]
ds_da = p.l0 * np.cos(nom["th_td"])
sol = info["sol"]
t = np.linspace(sol.t[0], sol.t[-1], 20001)
z = sol.sol(t)[:4]
r = np.hypot(z[0], z[1])
F = np.array([grf(z[:, i], p) for i in range(0, z.shape[1], 10)])
q, r_s = design_weights(nom)
p_dare, K_s = dare_scalar_closed(nom["a"], nom["b"], q, r_s)

rows = [
    ("着地角 alpha* [rad]", nom["th_td"], po["alpha_star_rad"]),
    ("支撑时长 [s]", info["t_stance"], po["T_stance_s"]),
    ("下落腾空时长 [s]", info["t_flight_down"], po["T_flight1_s"]),
    ("步态周期 T [s]", nom["T"], po["T_step_s"]),
    ("v_x* T [m]", nom["vx"] * nom["T"], po["step_length_m"]),
    ("最小腿长 [m]", r.min(), po["l_min_m"]),
    ("峰值法向力 [N]", F[:, 1].max(), po["Fz_max_N"]),
    ("顶点机械能 [J]", nom["E"], po["E_total_J"]),
    ("A_11", nom["A"][0, 0], lin["A_P"][0][0]),
    ("A_12", nom["A"][0, 1], lin["A_P"][0][1]),
    ("A_21", nom["A"][1, 0], lin["A_P"][1][0]),
    ("A_22", nom["A"][1, 1], lin["A_P"][1][1]),
    ("B_1 [每 rad]", nom["B"][0, 0] * ds_da, lin["B_P"][0][0]),
    ("B_2 [每 rad]", nom["B"][1, 0] * ds_da, lin["B_P"][1][0]),
    ("降阶乘子 a", nom["a"], red["a_P"]),
    ("降阶输入系数 b [每 rad]", nom["b"] * ds_da, red["b_P"]),
    ("DARE 解 p（q=10, r=1）", p_dare, dare["P_DARE"][0][0]),
    ("反馈增益 K [rad/(m/s)]", K_s / ds_da, dare["K_DARE"][0][0]),
]
out = [dict(name=n, ours=float(a), main=float(b), abs_diff=float(abs(a - b)), rel_diff=float(abs(a - b) / max(abs(b), 1e-300)))
       for n, a, b in rows]
dump("crosscheck", dict(rows=out, max_rel_diff=max(o["rel_diff"] for o in out),
                        stride_distance=float(nom["vx"] * (info["t_flight_down"] + info["t_flight_up"]) + 2 * nom["s"]),
                        mean_speed=float((nom["vx"] * (info["t_flight_down"] + info["t_flight_up"]) + 2 * nom["s"]) / nom["T"])))
for o in out:
    print(f"{o['name']:<24s} {o['ours']: .12g}  {o['main']: .12g}  rel {o['rel_diff']:.1e}")
