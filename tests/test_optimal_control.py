"""中国科学技术大学《最优控制大作业》案例 4 —— 基础单元测试套件。

覆盖任务书第 22 页要求的全部基础单元测试项:

    1. 周期轨道与边界条件 (着地 / 离地 / 最高点 / 不动点 / 对称性 / 物理合理性
       / RK4 vs SciPy DOP853 跨求解器一致性)
    2. 机械能守恒 (dk = 0) 与能量注入 (dk != 0, 0.5 dk (l0 - l_min)^2)
    3. 周期轨道线性化 (Saltation 变分法 vs 中心差分) 与不可控模态
       (能量左特征向量 / 单位特征值 / 秩亏 / 2 输入全可控)
    4. 三级 DARE 残差与四解法一致性 (闭式解 / 值迭代 / Kleinman-Newton / SciPy)
    5. 离散 HJB (Bellman) 方程残差
    6. 离散 PMP 必要条件、横截条件与 DP / 间接法 / 直接法三轨一致性,
       以及单次打靶 vs 多重打靶的条件数定量对比
    7. 极端参数退化极限 (r/q -> 0, r/q -> inf)
    8. 约束 MPC 与无约束 DLQR 等价性 + SymPy 符号验证包 93/93 全通

运行::

    .venv/bin/pytest -v optimal_control_case4/tests/test_optimal_control.py

本文件只读 ``src/`` 与 ``data/``, 不修改任何既有文件。
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

# ----------------------------------------------------------------------
# 让测试无论从哪个工作目录运行都能 import src/ 下的模块
# ----------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import lqr_solvers as LQ          # noqa: E402
import slip_model as SM           # noqa: E402

_DATA = _PROJECT_ROOT / "data"

# ----------------------------------------------------------------------
# 统一容差
# ----------------------------------------------------------------------
TOL_MACHINE = 1e-12      # 精确线性代数 / 事件定位 / 残差证书
TOL_TIGHT = 1e-11        # 多轨一致性、对称性残差
TOL_CROSS = 1e-10        # RK4 vs DOP853 跨求解器
TOL_VARIATIONAL = 1e-7   # 变分线性化 vs 中心有限差分
TOL_MPC_LQR = 1e-8       # 有限时域 MPC 首步 vs 无限时域 DLQR
TOL_QP_CROSS = 1e-6      # SLSQP vs 手写 FISTA 的迭代点 (两者各自的终止判据所限)


def _scalar(x) -> float:
    """取出 1x1 / 0-d 数组或标量的唯一元素 (numpy >= 2 不允许 float(2-D))。"""
    arr = np.asarray(x, dtype=float)
    assert arr.size == 1, f"expected a single element, got shape {arr.shape}"
    return float(arr.reshape(-1)[0])


# ======================================================================
# 共享 fixtures (module 作用域: 周期轨道 / 线性化只算一次)
# ======================================================================
@pytest.fixture(scope="module")
def slip_params() -> SM.SLIPParams:
    return SM.SLIPParams()


@pytest.fixture(scope="module")
def periodic_orbit(slip_params):
    """``find_periodic_orbit``: 1D brentq 打靶 + RK4/SciPy 双求解器交叉验证。"""
    po = SM.find_periodic_orbit(slip_params, cross_check=True)
    assert po["ok"], f"周期轨道求解失败: {po.get('fail_reason')}"
    return po


@pytest.fixture(scope="module")
def alpha_star(periodic_orbit) -> float:
    return float(periodic_orbit["alpha_star"])


@pytest.fixture(scope="module")
def orbit_step(slip_params, alpha_star):
    """周期轨道上一整步的 RK4 仿真 (含轨迹), 用于边界条件与能量检验。"""
    r = SM.simulate_step_rk4(slip_params.y_apex_star, slip_params.vx_star,
                             alpha_star, slip_params, record_traj=True)
    assert r["ok"], f"周期轨道单步仿真失败: {r['fail_reason']}"
    return r


@pytest.fixture(scope="module")
def lin_saltation(slip_params, alpha_star):
    """解析着地偏导 + 支撑相变分方程 + Saltation + 截面投影。"""
    L = SM.linearize_poincare_saltation(slip_params, alpha_star)
    assert L["ok"], f"Saltation 线性化失败: {L.get('fail_reason')}"
    return L


@pytest.fixture(scope="module")
def lin_fd(slip_params, alpha_star):
    """全非线性混合仿真上的中心有限差分线性化 (独立交叉验证)。"""
    return SM.linearize_poincare_fd(slip_params, alpha_star, eps=1e-6)


@pytest.fixture(scope="module")
def actuated_slip(slip_params, alpha_star, lin_saltation):
    """2 输入 (落脚角 + 蹬伸刚度) 的全可控线性化。"""
    AC = SM.linearize_actuated_slip(slip_params, alpha_star, lin=lin_saltation)
    assert AC["ok"], f"2 输入线性化失败: {AC.get('fail_reason')}"
    return AC


@pytest.fixture(scope="module")
def lip():
    """LIP 精确 ZOH 离散化 (Ts = 0.1 s, z0 = 0.8 m)。"""
    return LQ.lip_discrete_matrices(0.1, 0.8)


@pytest.fixture(scope="module")
def lqr_2d(lip):
    """2D SLIP-LIP 的 LQR 权重与三种 DARE 解。"""
    Ad, Bd = lip["Ad"], lip["Bd"]
    Q = np.diag([100.0, 1.0])
    R = np.array([[4.0]])
    return {
        "A": Ad, "B": Bd, "Q": Q, "R": R,
        "vi": LQ.dare_value_iteration(Ad, Bd, Q, R),
        "kn": LQ.dare_kleinman_newton(Ad, Bd, Q, R),
        "sp": LQ.dare_scipy(Ad, Bd, Q, R),
    }


@pytest.fixture(scope="module")
def finite_horizon(lip, lqr_2d):
    """有限时域 N = 10 的四条求解轨道 (DP / 单次打靶 / 多重打靶 / KKT QP)。"""
    Ad, Bd = lip["Ad"], lip["Bd"]
    Q, R = lqr_2d["Q"], lqr_2d["R"]
    PN = lqr_2d["sp"]["P"]
    x0 = np.array([0.08, -0.35])
    N = 10
    return {
        "A": Ad, "B": Bd, "Q": Q, "R": R, "PN": PN, "x0": x0, "N": N,
        "dp": LQ.solve_finite_lqr_dp(Ad, Bd, Q, R, PN, x0, N),
        "ss": LQ.solve_finite_lqr_pmp_single_shooting(Ad, Bd, Q, R, PN, x0, N),
        "ms": LQ.solve_finite_lqr_pmp_multiple_shooting(Ad, Bd, Q, R, PN, x0, N),
        "kkt": LQ.solve_finite_lqr_direct_qp_kkt(Ad, Bd, Q, R, PN, x0, N),
    }


@pytest.fixture(scope="module")
def mpc_setup(lip):
    """约束 MPC 的统一设定 (Np = 14, Pf = P_DARE(Q3, R3))。"""
    Ad, Bd = lip["Ad"], lip["Bd"]
    Q = np.diag([100.0, 1.0])
    R = np.array([[1.0]])
    sp = LQ.dare_scipy(Ad, Bd, Q, R)
    return {
        "A": Ad, "B": Bd, "Q": Q, "R": R,
        "Pf": sp["P"], "K_dare": sp["K"], "sp": sp,
        "x0": np.array([0.10, -0.55]), "Np": 14, "u_box": 0.09,
    }


@pytest.fixture(scope="module")
def symbolic_report():
    """``data/symbolic_derivation.json`` —— SymPy 符号验证包。"""
    path = _DATA / "symbolic_derivation.json"
    assert path.is_file(), f"符号推导结果文件缺失: {path}"
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# ======================================================================
# 1. 周期轨道与边界条件
# ======================================================================
def test_touchdown_boundary_condition(slip_params, alpha_star, orbit_step):
    """着地边界条件 y_td == l0 * cos(alpha*), x_td - x_foot == -l0 sin(alpha*)。"""
    p = slip_params
    tr = orbit_step["traj"]
    ph = tr["phase"]
    # 腾空相 (phase 0) 的最后一个采样点就是二分法精确定位的着地状态
    i_td = int(np.max(np.where(ph == 0)[0]))

    y_td = float(tr["y"][i_td])
    y_td_target = p.l0 * math.cos(alpha_star)
    assert abs(y_td - y_td_target) < TOL_MACHINE, (
        f"y_td = {y_td!r} != l0*cos(alpha*) = {y_td_target!r}")

    # 足端在质心前方: dx_td = -l0 sin(alpha*)
    dx_td = float(tr["x"][i_td]) - orbit_step["x_foot"]
    assert abs(dx_td + p.l0 * math.sin(alpha_star)) < TOL_MACHINE

    # 着地瞬间腿长恰为自然长度, 且必须是下降支
    l_td = math.hypot(dx_td, y_td)
    assert abs(l_td - p.l0) < TOL_MACHINE
    assert orbit_step["vy_td"] < 0.0, "着地必须发生在 vy < 0 的下降支"

    # 事件定位残差本身
    assert orbit_step["event_residuals"]["touchdown"] < TOL_MACHINE

    # 腿的方向角 theta_td = +alpha* (足端 -> 质心, 相对竖直)
    theta_td = math.atan2(-dx_td, y_td)
    assert abs(theta_td - alpha_star) < TOL_MACHINE


def test_liftoff_boundary_condition(slip_params, orbit_step):
    """离地边界条件 l_lo == l0 且 ldot_lo > 0 (横截性)。"""
    p = slip_params
    assert abs(orbit_step["l_lo_err"]) < TOL_MACHINE, (
        f"l_lo - l0 = {orbit_step['l_lo_err']!r}")

    l_lo = math.hypot(orbit_step["dx_lo"], orbit_step["dy_lo"])
    assert abs(l_lo - p.l0) < TOL_MACHINE

    assert orbit_step["ldot_lo"] > 0.0, "离地必须发生在蹬伸 (ldot > 0) 阶段"
    assert orbit_step["vy_lo"] > 0.0, "离地后必须还有上升段才能到下一最高点"
    assert orbit_step["event_residuals"]["liftoff"] < TOL_MACHINE

    # 离地时弹簧力为零 => 质心在足端前方 (dx_lo > 0), 腿向后倾 theta_lo < 0
    assert orbit_step["dx_lo"] > 0.0
    assert orbit_step["theta_lo"] < 0.0


def test_apex_condition(orbit_step):
    """最高点条件 vy_apex == 0 (Poincare 截面 Sigma = {vy = 0})。"""
    tr = orbit_step["traj"]
    vy_apex = float(tr["vy"][-1])
    assert abs(vy_apex) < TOL_MACHINE, f"vy_apex = {vy_apex!r} != 0"
    assert orbit_step["event_residuals"]["apex"] < TOL_MACHINE

    # 起点同样在截面上 (apex -> apex 映射)
    assert abs(float(tr["vy"][0])) < TOL_MACHINE

    # 三个事件的定位残差都在机器精度
    assert max(orbit_step["event_residuals"].values()) < TOL_MACHINE


def test_periodic_orbit_fixed_point_residual(slip_params, periodic_orbit):
    """不动点残差: y_apex_next - y_apex* 与 vx_next - vx* 均 < 1e-11。"""
    po = periodic_orbit
    assert abs(po["res_y_apex"]) < TOL_TIGHT, (
        f"res_y_apex = {po['res_y_apex']!r}")
    assert abs(po["res_vx"]) < TOL_TIGHT, f"res_vx = {po['res_vx']!r}"

    # 打靶方程只用了 y_apex; vx_next = vx* 是能量守恒推出的独立副产品
    assert 0.0 < po["alpha_star"] < 0.5 * math.pi
    assert po["bracket"][0] < po["alpha_star"] < po["bracket"][1]

    # 直接复算一步, 确认不动点性质不依赖 find_periodic_orbit 的内部状态
    r = SM.simulate_step_rk4(slip_params.y_apex_star, slip_params.vx_star,
                             po["alpha_star"], slip_params, record_traj=False)
    assert r["ok"]
    assert abs(r["y_apex_next"] - slip_params.y_apex_star) < TOL_TIGHT
    assert abs(r["vx_next"] - slip_params.vx_star) < TOL_TIGHT


def test_periodic_orbit_symmetry_residuals(periodic_orbit):
    """对称性残差 (支撑相关于最大压缩时刻的 x 反射对称) 全部 < 1e-11。"""
    po = periodic_orbit
    checks = {
        "theta_lo + alpha*": po["sym_theta_lo_plus_alpha"],
        "vx_lo - vx_td (净水平冲量 = 0)": po["sym_vx_lo_minus_vx_td"],
        "vy_lo + vy_td": po["sym_vy_lo_plus_vy_td"],
        "T_flight2 - T_flight1": po["sym_T_flight"],
    }
    for name, res in checks.items():
        assert abs(res) < TOL_TIGHT, f"对称性残差 {name} = {res!r} 超过 {TOL_TIGHT}"

    # theta_lo = -alpha* 的等价表述: 着地 / 离地所需摩擦系数相同
    assert abs(po["td_friction_ratio"] - po["lo_friction_ratio"]) < 1e-10


def test_periodic_orbit_physical_all_ok(slip_params, periodic_orbit):
    """所有物理合理性条件 physical_all_ok == True (逐项断言)。"""
    p = slip_params
    po = periodic_orbit
    failed = [name for name, ok in po["physical"].items() if not ok]
    assert not failed, f"未通过的物理合理性判据: {failed}"
    assert po["physical_all_ok"] is True

    # 逐项复核判据本身的数值
    assert po["Fz_min"] >= -1e-9                       # 单边弹簧, 腿不拉地
    assert po["y_min"] > 0.0                           # 质心始终在地面以上
    assert po["l_min"] > 0.5 * p.l0                    # 腿未塌缩
    assert po["max_compression_ratio"] < 0.30
    assert po["max_friction_ratio"] < 0.8
    assert 0.0 < po["duty_factor"] < 1.0               # 存在腾空相
    assert po["rk4"]["vx_next"] > 0.0                  # 向前奔跑
    assert abs(po["rel_energy_err"]) < 1e-10

    # 压缩率与最短腿长互相一致, 峰值地反力在合理的体重倍数范围内
    assert abs(po["max_compression_ratio"]
               - (p.l0 - po["l_min"]) / p.l0) < 1e-14
    assert 1.0 < po["Fz_max_bw"] < 10.0


def test_rk4_vs_scipy_dop853_cross_solver_consistency(slip_params,
                                                      periodic_orbit,
                                                      alpha_star):
    """RK4 + 二分 vs SciPy DOP853 + 根定位: 事件类指标一致性 < 1e-10。"""
    po = periodic_orbit
    assert po["cross_check"] is not None
    assert po["cross_check_max_tight"] < TOL_CROSS, (
        f"事件类指标最大偏差 = {po['cross_check_max_tight']!r}")

    # 两种积分器各自独立打靶得到的 alpha* 也必须一致
    assert abs(po["alpha_star_diff"]) < TOL_TIGHT

    # 直接在周期轨道上再做一次逐键对比
    r_rk4 = SM.simulate_step_rk4(slip_params.y_apex_star, slip_params.vx_star,
                                 alpha_star, slip_params, record_traj=False)
    r_sp = SM.simulate_step_scipy(slip_params.y_apex_star, slip_params.vx_star,
                                  alpha_star, slip_params, record_traj=False)
    assert r_rk4["ok"] and r_sp["ok"]
    assert r_rk4["method"] == "rk4" and r_sp["method"] == "scipy_dop853"
    for key in ("y_apex_next", "vx_next", "theta_lo", "T_flight1", "T_stance",
                "T_flight2", "T_step", "l_min", "y_min", "z0_mean",
                "vx_lo", "vy_lo", "vx_td", "vy_td"):
        diff = r_rk4[key] - r_sp[key]
        assert abs(diff) < TOL_CROSS, f"{key}: RK4 - SciPy = {diff!r}"


# ======================================================================
# 2. 机械能守恒与能量注入
# ======================================================================
def test_passive_slip_mechanical_energy_conservation(slip_params, alpha_star,
                                                     orbit_step):
    """无阻尼被动 SLIP (dk = 0): 机械能相对误差 < 1e-12 (两种积分器 + 逐点)。"""
    assert abs(orbit_step["rel_energy_err"]) < TOL_MACHINE, (
        f"RK4 rel_energy_err = {orbit_step['rel_energy_err']!r}")
    assert abs(orbit_step["E_inject"]) / orbit_step["E_init"] < TOL_MACHINE

    # 整条轨迹逐点守恒 (动能 + 重力势能 + 弹性势能)
    tr = orbit_step["traj"]
    dE_rel = float(np.max(np.abs(tr["E"] - orbit_step["E_init"]))
                   / orbit_step["E_init"])
    assert dE_rel < TOL_MACHINE, f"逐点能量相对偏差 = {dE_rel!r}"

    # SciPy DOP853 独立复核 (rtol 必须收到 1e-13: 积分器自身的 rtol 就是
    # 相对能量误差的下界, 默认 rtol = 1e-12 时它恰好停在 ~1e-12 量级)
    r_sp = SM.simulate_step_scipy(slip_params.y_apex_star, slip_params.vx_star,
                                  alpha_star, slip_params, dk=0.0,
                                  record_traj=False, rtol=1e-13, atol=1e-15)
    assert r_sp["ok"]
    assert abs(r_sp["rel_energy_err"]) < TOL_MACHINE, (
        f"DOP853 rel_energy_err = {r_sp['rel_energy_err']!r}")

    # 解析一致性: E = m g y_apex + 0.5 m vx^2
    p = slip_params
    E_theory = p.m * p.g * p.y_apex_star + 0.5 * p.m * p.vx_star ** 2
    assert abs(orbit_step["E_init"] - E_theory) < 1e-12 * E_theory


@pytest.mark.parametrize("dk", [300.0, -300.0, 1000.0, -1000.0])
def test_active_stiffness_energy_injection_matches_theory(slip_params,
                                                          alpha_star, dk):
    """主动蹬伸刚度调制 (dk != 0): Delta_E == 0.5 * dk * (l0 - l_min)^2。"""
    p = slip_params
    r = SM.simulate_step_rk4(p.y_apex_star, p.vx_star, alpha_star, p, dk=dk,
                             record_traj=False)
    assert r["ok"], r["fail_reason"]

    inject = r["E_inject"]
    theory = 0.5 * dk * (p.l0 - r["l_min"]) ** 2
    assert abs(r["E_inject_theory"] - theory) < 1e-15 * max(abs(theory), 1.0)

    err = abs(inject - theory)
    assert err < TOL_TIGHT, (
        f"dk = {dk}: Delta_E = {inject!r} vs 0.5*dk*(l0-l_min)^2 = {theory!r}, "
        f"|err| = {err!r}")

    # 注入符号与 dk 一致, 且确实改变了总能量
    assert np.sign(inject) == np.sign(dk)
    assert abs(inject) > 1e-3

    # SciPy DOP853 独立复核同一个注入量
    r_sp = SM.simulate_step_scipy(p.y_apex_star, p.vx_star, alpha_star, p,
                                  dk=dk, record_traj=False)
    assert r_sp["ok"]
    assert abs(r_sp["E_inject"] - theory) < 1e-9
    assert abs(r["y_apex_next"] - r_sp["y_apex_next"]) < 1e-9
    assert abs(r["vx_next"] - r_sp["vx_next"]) < 1e-9


def test_energy_conservation_under_terrain_perturbation(slip_params,
                                                        alpha_star):
    """地形扰动 dy_ground != 0 时 (dk = 0) 绝对机械能仍严格守恒。"""
    p = slip_params
    for dyg in (-0.03, 0.0, 0.03):
        r = SM.simulate_step_rk4(p.y_apex_star, p.vx_star, alpha_star, p,
                                 dy_ground=dyg, record_traj=False)
        assert r["ok"], f"dy_ground = {dyg}: {r['fail_reason']}"
        assert abs(r["rel_energy_err"]) < TOL_MACHINE, (
            f"dy_ground = {dyg}: rel_energy_err = {r['rel_energy_err']!r}")

        r_sp = SM.simulate_step_scipy(p.y_apex_star, p.vx_star, alpha_star, p,
                                      dy_ground=dyg, record_traj=False)
        assert r_sp["ok"]
        assert abs(r["y_apex_next"] - r_sp["y_apex_next"]) < 1e-9


# ======================================================================
# 3. 周期轨道线性化与不可控模态
# ======================================================================
def test_saltation_linearization_vs_central_difference(lin_saltation, lin_fd):
    """Saltation 变分线性化 vs 全非线性中心有限差分: 一致性 < 1e-7。"""
    L, FD = lin_saltation, lin_fd
    eA = float(np.linalg.norm(L["A_P"] - FD["A_P_fd"]))
    eB = float(np.linalg.norm(L["B_P"] - FD["B_P_fd"]))
    assert eA < TOL_VARIATIONAL, f"||A_P - A_P_fd||_F = {eA!r}"
    assert eB < TOL_VARIATIONAL, f"||B_P - B_P_fd||_F = {eB!r}"

    # 非齐次变分方程给出的 d/d(dk) 灵敏度同样与有限差分一致 (相对误差)
    rel_dk = (float(np.linalg.norm(L["B_dk"] - FD["B_dk_fd"]))
              / float(np.linalg.norm(L["B_dk"])))
    assert rel_dk < 1e-6, f"B_dk 相对误差 = {rel_dk!r}"

    # Liouville 定理: 支撑相向量场无散度 => det(Phi) = 1
    assert abs(float(np.linalg.det(L["Phi"])) - 1.0) < 1e-10

    # 漏掉着地事件时间变分 (S0z[3,0] = -1/t1) 会造成 O(1) 错误 —— 有限差分可检出
    S0z_bad = L["S0z"].copy()
    S0z_bad[3, 0] = 0.0
    A_bad = L["D"] @ L["E_s"] @ S0z_bad
    assert float(np.linalg.norm(A_bad - FD["A_P_fd"])) > 0.1


def test_saltation_projection_structure(lin_saltation):
    """严格验证 ||D @ f_lo|| < 1e-12 且 ||E_s - Phi||_F > 1.0。"""
    L = lin_saltation

    # (i) 最高点不变量 (y_apex, vx) 沿腾空向量场的李导数恒为零
    D_f_lo = L["D"] @ L["f_lo"]
    nrm = float(np.linalg.norm(D_f_lo))
    assert nrm < TOL_MACHINE, f"||D f_lo|| = {nrm!r} (解析上应恒为 0)"
    assert L["D_f_lo_norm"] < TOL_MACHINE

    # (ii) Saltation 修正项本身是非零的秩 1 项
    salt = float(np.linalg.norm(L["E_s"] - L["Phi"], "fro"))
    assert salt > 1.0, f"||E_s - Phi||_F = {salt!r} 应 > 1.0"
    assert L["salt_rank1_norm"] > 1.0
    assert int(np.linalg.matrix_rank(L["E_s"] - L["Phi"], tol=1e-9 * salt)) == 1

    # (iii) 于是对最高点截面 A_P_no_salt == A_P 是恒等式而非巧合
    assert L["dA_salt_norm"] < TOL_MACHINE
    assert L["dB_salt_norm"] < TOL_MACHINE
    assert float(np.max(np.abs(L["A_P"] - L["A_P_no_salt"]))) < TOL_MACHINE

    # (iv) 离地守卫的横截性 grad_g^T f_lo = ldot_lo > 0
    assert L["transversality"] > 0.0
    assert abs(float(L["grad_g"] @ L["f_lo"]) - L["transversality"]) < 1e-12

    # (v) 投影算子幂等: Proj^2 = Proj
    Proj = L["Proj"]
    assert float(np.max(np.abs(Proj @ Proj - Proj))) < 1e-12


def test_energy_left_eigenvector_and_unit_eigenvalue(slip_params,
                                                     lin_saltation):
    """保守 SLIP: w_E A_P ≈ w_E, w_E B_P ≈ 0, lambda_1 ≈ 1。"""
    p = slip_params
    L = lin_saltation

    w_E = L["w_E"]
    assert np.allclose(w_E, [p.m * p.g, p.m * p.vx_star], rtol=0, atol=1e-12)

    res_left = w_E @ L["A_P"] - w_E
    assert float(np.linalg.norm(res_left)) < 1e-9, (
        f"w_E A_P - w_E = {res_left!r}")
    assert L["w_E_residual_norm"] < 1e-9

    res_B = float((w_E @ L["B_P"])[0])
    assert abs(res_B) < 1e-9, f"w_E B_P = {res_B!r} (落脚角不改变能量)"
    assert abs(L["w_E_B_P"]) < 1e-9

    # 单位特征值 lambda_1 = 1
    assert L["eig_unit_err"] < 1e-9, f"|lambda_1 - 1| = {L['eig_unit_err']!r}"
    evals = np.linalg.eigvals(L["A_P"])
    assert float(np.min(np.abs(evals - 1.0))) < 1e-9

    # 等能量流形 1D 降维: a_P == 非单位特征值 == trace(A_P) - 1
    assert L["a_P_colinearity_res"] < 1e-10
    assert L["a_P_vs_eig"] < 1e-10
    assert abs(L["a_P"] - L["a_P_from_trace"]) < 1e-9
    assert abs(L["w_E"] @ L["p_tan"]) < 1e-9


def test_passive_slip_controllability_rank_one(lin_saltation):
    """被动 2D SLIP 的可控性矩阵 [B_P, A_P B_P] 秩严格等于 1。"""
    L = lin_saltation
    C = L["ctrb_matrix_2d"]
    assert C.shape == (2, 2)
    assert np.allclose(C, np.hstack([L["B_P"], L["A_P"] @ L["B_P"]]),
                       rtol=0, atol=1e-14)

    assert L["ctrb_rank_2d"] == 1, f"rank = {L['ctrb_rank_2d']}, 期望 1"

    svals = L["ctrb_svals_2d"]
    assert svals[0] > 1e-3                              # 第一个方向有权限
    assert svals[1] / svals[0] < 1e-9, (                # 第二个方向被能量零化
        f"奇异值比 = {svals[1] / svals[0]!r}")
    assert abs(float(np.linalg.det(C))) < 1e-9

    # 1D 降维方向上仍然可控 (b_P != 0), 落脚角只能在等能量流形内重分配能量
    assert abs(L["b_P"]) > 1e-3
    assert math.isfinite(L["deadbeat_gain_1d"])


def test_actuated_slip_full_rank_controllability_and_gramian(slip_params,
                                                             actuated_slip):
    """主动 2 输入 SLIP: 可控性矩阵满秩 (rank == 2) 且 Gramian 严格正定。"""
    AC = actuated_slip
    assert AC["A_act"].shape == (2, 2)
    assert AC["B_act"].shape == (2, 2)

    assert AC["ctrb_rank"] == 2, f"rank[B, AB] = {AC['ctrb_rank']}, 期望 2"
    assert AC["rank_B"] == 2
    assert AC["ctrb_matrix"].shape == (2, 4)

    w_eig = AC["gramian_eigvals"]
    assert AC["gramian_min_eig"] > 0.0, "可控性 Gramian 必须正定"
    assert float(np.min(w_eig)) > 1e-6
    assert AC["gramian_pos_def"] is True
    assert AC["fully_controllable"] is True

    # Gramian 对称 + Cholesky 可分解 (正定的构造性证明)
    W = AC["gramian"]
    assert float(np.max(np.abs(W - W.T))) < 1e-14
    np.linalg.cholesky(W)                               # 非正定会抛异常

    # 第二个输入 (蹬伸刚度) 恰好打开了能量方向
    wEB = AC["w_E_B_act"]
    assert abs(float(wEB[0])) < 1e-9                    # d_alpha: 保守方向
    assert abs(float(wEB[1]) - AC["w_E_B_dk_theory"]) < 1e-6
    assert float(wEB[1]) > 0.0

    # 与 lqr_solvers 的独立 Gramian 实现交叉一致
    gr = LQ.controllability_gramian(AC["A_act"], AC["B_act"], 2)
    assert gr["rank_ctrl_matrix"] == 2
    assert gr["is_controllable"] is True
    assert float(np.max(np.abs(gr["Wc"] - W))) < 1e-12


# ======================================================================
# 4. 三级 DARE 残差与一致性
# ======================================================================
def _assert_four_dare_solvers_agree(a: float, b: float, q: float, r: float,
                                    label: str):
    """1D 标量 plant 上四解法 (闭式 / 值迭代 / Kleinman-Newton / SciPy) 一致。"""
    an = LQ.dare_analytical_1d(a, b, q, r)
    vi = LQ.dare_value_iteration(a, b, q, r)
    kn = LQ.dare_kleinman_newton(a, b, q, r)
    sp = LQ.dare_scipy(a, b, q, r)

    ps = {"analytical": an["p"], "value_iteration": _scalar(vi["P"]),
          "kleinman_newton": _scalar(kn["P"]), "scipy": _scalar(sp["P"])}
    Ks = {"analytical": an["K"], "value_iteration": _scalar(vi["K"]),
          "kleinman_newton": _scalar(kn["K"]), "scipy": _scalar(sp["K"])}

    assert max(ps.values()) - min(ps.values()) < TOL_TIGHT, (
        f"{label}: P 四解法不一致 {ps}")
    assert max(Ks.values()) - min(Ks.values()) < TOL_TIGHT, (
        f"{label}: K 四解法不一致 {Ks}")

    # 闭式解的解析一致性: K = b p a / (r + b^2 p), lam_cl = a - b K
    p_star = an["p"]
    assert p_star > 0.0
    assert abs(an["K"] - (b * p_star * a) / (r + b * b * p_star)) < 1e-14
    assert abs(an["lam_cl"] - (a - b * an["K"])) < 1e-14
    assert abs(an["lam_cl"]) < 1.0, f"{label}: 闭环不稳定 {an['lam_cl']}"

    # 四者的 DARE 残差证书
    assert an["residual"] < TOL_MACHINE
    for name, sol in (("value_iteration", vi), ("kleinman_newton", kn),
                      ("scipy", sp)):
        assert sol["dare_residual"] < TOL_MACHINE, (
            f"{label}/{name}: DARE 残差 = {sol['dare_residual']!r}")
        assert LQ.dare_residual(a, b, q, r, sol["P"]) < TOL_MACHINE
    assert LQ.dare_residual(a, b, q, r, np.array([[p_star]])) < TOL_MACHINE

    assert vi["converged"] and kn["converged"]
    # Newton 是二次收敛, 迭代次数必须远少于线性收敛的值迭代
    assert kn["n_iter"] < vi["n_iter"]
    return an


@pytest.mark.parametrize("q,r", [(1.0, 0.01), (100.0, 1.0), (10.0, 10.0)])
def test_dare_four_solvers_agree_on_1d_reduced_slip(lin_saltation, q, r):
    """1D 降维 SLIP (等能量流形上 d vx+ = a_P d vx + b_P d alpha) 的四解法一致性。"""
    a_P, b_P = lin_saltation["a_P"], lin_saltation["b_P"]
    assert abs(a_P) > 1.0, "该参数下被动 SLIP 应是不稳定的 (需要反馈)"
    assert abs(b_P) > 1e-3
    _assert_four_dare_solvers_agree(a_P, b_P, q, r,
                                    f"1D reduced SLIP (q={q}, r={r})")


@pytest.mark.parametrize("q,r", [(100.0, 1.0), (1.0, 1.0), (1.0, 100.0)])
def test_dare_four_solvers_agree_on_1d_slip_lip(lip, q, r):
    """1D SLIP-LIP (a = cosh(wTs), b = -w sinh(wTs)) 的四解法一致性。"""
    a, b = lip["a"], lip["b"]
    assert abs(a - math.cosh(lip["omega"] * lip["Ts"])) < 1e-14
    assert abs(b + lip["omega"] * math.sinh(lip["omega"] * lip["Ts"])) < 1e-14
    assert abs(a) > 1.0, "LIP 是开环不稳定的 (倒立摆)"
    _assert_four_dare_solvers_agree(a, b, q, r, f"1D SLIP-LIP (q={q}, r={r})")


def test_dare_three_solvers_agree_on_2d_slip_lip(lqr_2d):
    """2D SLIP-LIP: 值迭代 / Kleinman-Newton / SciPy 三者一致且 DARE 残差 < 1e-12。"""
    A, B, Q, R = lqr_2d["A"], lqr_2d["B"], lqr_2d["Q"], lqr_2d["R"]
    vi, kn, sp = lqr_2d["vi"], lqr_2d["kn"], lqr_2d["sp"]

    pairs = (("vi-sp", vi["P"], sp["P"]), ("kn-sp", kn["P"], sp["P"]),
             ("kn-vi", kn["P"], vi["P"]))
    for name, P1, P2 in pairs:
        err = float(np.linalg.norm(P1 - P2, "fro"))
        assert err < TOL_TIGHT, f"||P_{name}||_F = {err!r}"
    for name, sol in (("vi", vi), ("kn", kn)):
        err = float(np.linalg.norm(sol["K"] - sp["K"], "fro"))
        assert err < TOL_TIGHT, f"||K_{name} - K_scipy||_F = {err!r}"

    for name, sol in (("vi", vi), ("kn", kn), ("sp", sp)):
        assert sol["dare_residual"] < TOL_MACHINE, (
            f"{name}: DARE 残差 = {sol['dare_residual']!r}")
        assert LQ.dare_residual(A, B, Q, R, sol["P"]) < TOL_MACHINE

    # 解的结构性质: P 对称正定, 闭环 Schur 稳定
    for name, sol in (("vi", vi), ("kn", kn), ("sp", sp)):
        P = sol["P"]
        assert float(np.max(np.abs(P - P.T))) < 1e-12, name
        assert float(np.min(np.linalg.eigvalsh(P))) > 0.0, name
        assert float(np.max(np.abs(sol["eigvals"]))) < 1.0, name
        np.linalg.cholesky(P)                   # 正定的构造性证明
    assert vi["converged"] and kn["converged"]
    assert kn["n_iter"] < vi["n_iter"]      # 二次收敛 vs 线性收敛

    # 增益由 P 唯一决定: K = (R + B'PB)^{-1} B'PA
    S = R + B.T @ sp["P"] @ B
    K_manual = np.linalg.solve(S, B.T @ sp["P"] @ A)
    assert float(np.max(np.abs(K_manual - sp["K"]))) < 1e-12


# ======================================================================
# 5. 离散 HJB / Bellman 方程残差
# ======================================================================
@pytest.mark.parametrize("seed", [0, 1, 20261214])
def test_discrete_hjb_bellman_residual_random_states(lqr_2d, seed):
    """随机采样状态验证 V(x) = x'Px 精确满足 Bellman 方程 (残差 < 1e-12)。"""
    A, B, Q, R = lqr_2d["A"], lqr_2d["B"], lqr_2d["Q"], lqr_2d["R"]
    rng = np.random.default_rng(seed)
    # 物理尺度: CoM 偏移 ~5 cm, 速度 ~0.3 m/s
    xs = rng.normal(size=(300, 2)) * np.array([0.05, 0.30])

    for name, sol in (("value_iteration", lqr_2d["vi"]),
                      ("kleinman_newton", lqr_2d["kn"]),
                      ("scipy", lqr_2d["sp"])):
        be = LQ.bellman_residual(A, B, Q, R, sol["P"], sol["K"], xs)
        assert be["residuals"].shape == (300,)
        assert be["max_abs"] < TOL_MACHINE, (
            f"{name}: Bellman 绝对残差 = {be['max_abs']!r}")
        assert be["max_rel"] < TOL_MACHINE, (
            f"{name}: Bellman 相对残差 = {be['max_rel']!r}")
        assert float(np.min(be["V"])) >= 0.0          # V 半正定

    # 手写复核一遍 Bellman 方程, 不依赖 bellman_residual 的实现
    P, K = lqr_2d["sp"]["P"], lqr_2d["sp"]["K"]
    worst = 0.0
    for x in xs[:50]:
        u = -(K @ x)
        xn = A @ x + B @ u
        lhs = float(x @ P @ x)
        rhs = float(x @ Q @ x + u @ R @ u + xn @ P @ xn)
        worst = max(worst, abs(lhs - rhs))
    assert worst < TOL_MACHINE, f"手写 Bellman 残差 = {worst!r}"


def test_bellman_optimal_control_minimises_the_right_hand_side(lqr_2d):
    """u* = -Kx 确实是 Bellman 右端的极小点 (任何扰动都使代价严格上升)。"""
    A, B, Q, R = lqr_2d["A"], lqr_2d["B"], lqr_2d["Q"], lqr_2d["R"]
    P, K = lqr_2d["sp"]["P"], lqr_2d["sp"]["K"]
    rng = np.random.default_rng(2026)

    def rhs(x, u):
        xn = A @ x + B @ u
        return float(x @ Q @ x + u @ R @ u + xn @ P @ xn)

    for _ in range(20):
        x = rng.normal(size=2) * np.array([0.05, 0.30])
        u_star = -(K @ x)
        base = rhs(x, u_star)
        assert abs(base - float(x @ P @ x)) < TOL_MACHINE
        for du in (-1e-2, -1e-3, 1e-3, 1e-2):
            assert rhs(x, u_star + du) > base - 1e-18, "u* 不是极小点"
        # 二阶增量恰为 (R + B'PB) du^2
        H_u = _scalar(R + B.T @ P @ B)
        du = 1e-3
        pred = H_u * du * du
        assert abs((rhs(x, u_star + du) - base) - pred) <= 1e-9 * max(pred, 1e-18)


# ======================================================================
# 6. 离散 PMP 必要条件、横截条件与双轨一致性
# ======================================================================
def test_finite_horizon_triple_track_agreement(finite_horizon):
    """DP Riccati / PMP 多重打靶 / 直接法 QP-KKT 在 X, U, J 上一致 (< 1e-11)。"""
    fh = finite_horizon
    dp = fh["dp"]
    N, n, m = fh["N"], 2, 1

    assert dp["X"].shape == (N + 1, n)
    assert dp["U"].shape == (N, m)
    assert dp["Lam"].shape == (N + 1, n)
    assert abs(dp["J"] - dp["J_from_P"]) < TOL_MACHINE   # J* = 1/2 x0'P_0 x0

    for label in ("ss", "ms", "kkt"):
        sol = fh[label]
        assert abs(sol["J"] - dp["J"]) < TOL_TIGHT, (
            f"{label}: |J - J_DP| = {abs(sol['J'] - dp['J'])!r}")
        assert float(np.max(np.abs(sol["X"] - dp["X"]))) < TOL_TIGHT, label
        assert float(np.max(np.abs(sol["U"] - dp["U"]))) < TOL_TIGHT, label
        assert float(np.max(np.abs(sol["Lam"] - dp["Lam"]))) < TOL_TIGHT, label

    # 各自的线性系统残差
    assert fh["kkt"]["kkt_residual"] < TOL_MACHINE
    assert fh["ms"]["linsys_residual"] < TOL_MACHINE

    # 直接法第五轨 (SciPy 数值优化器) —— 本质上是迭代求解, 容差天然更松
    nlp = LQ.solve_finite_lqr_direct_qp_scipy(fh["A"], fh["B"], fh["Q"],
                                              fh["R"], fh["PN"], fh["x0"], N,
                                              method="BFGS")
    assert float(np.max(np.abs(nlp["U"] - dp["U"]))) < 1e-6
    assert abs(nlp["J"] - dp["J"]) / abs(dp["J"]) < 1e-6


def test_costate_equals_qp_lagrange_multiplier(finite_horizon):
    """协态 / 拉格朗日乘子对应: Lam[k+1] == Nu[k] (机器精度)。"""
    fh = finite_horizon
    dp, kkt = fh["dp"], fh["kkt"]
    N = fh["N"]

    assert kkt["Nu"].shape == (N, 2)
    err = float(np.max(np.abs(kkt["Nu"] - dp["Lam"][1:])))
    assert err < TOL_TIGHT, f"||Nu - Lam[1:]||_max = {err!r}"

    for k in range(N):
        assert np.allclose(kkt["Nu"][k], dp["Lam"][k + 1], rtol=0,
                           atol=TOL_TIGHT), f"k = {k}"

    # 初始条件乘子 mu = -lam_0
    assert float(np.max(np.abs(kkt["mu_init"] + dp["Lam"][0]))) < TOL_TIGHT

    # DP 的协态确实是 lam_k = P_k x_k
    for k in range(N + 1):
        assert np.allclose(dp["Lam"][k], dp["P_seq"][k] @ dp["X"][k],
                           rtol=0, atol=1e-13), f"k = {k}"

    # 间接法两条轨道的协态也一致
    assert float(np.max(np.abs(fh["ms"]["Lam"] - dp["Lam"]))) < TOL_TIGHT
    assert float(np.max(np.abs(fh["ss"]["Lam"] - dp["Lam"]))) < TOL_TIGHT


def test_pmp_necessary_conditions_and_transversality(finite_horizon):
    """PMP 动力学 / 协态 / 驻点控制 / 终端横截条件残差全部 < 1e-11。"""
    fh = finite_horizon
    A, B, Q, R, PN, x0, N = (fh["A"], fh["B"], fh["Q"], fh["R"], fh["PN"],
                             fh["x0"], fh["N"])

    for label in ("dp", "ss", "ms", "kkt"):
        res = fh[label]["pmp_residuals"]
        for cond in ("dynamics", "costate", "stationarity", "transversality",
                     "initial"):
            assert res[cond] < TOL_TIGHT, (
                f"{label}: PMP 条件 '{cond}' 残差 = {res[cond]!r}")
        assert res["max"] < TOL_TIGHT
        assert res["max_rel"] < TOL_MACHINE

    # 手写逐条复核 (不依赖 _pmp_residuals)
    dp = fh["dp"]
    X, U, Lam = dp["X"], dp["U"], dp["Lam"]
    r_dyn = r_cos = r_sta = 0.0
    for k in range(N):
        r_dyn = max(r_dyn, float(np.max(np.abs(
            X[k + 1] - (A @ X[k] + B @ U[k])))))
        r_cos = max(r_cos, float(np.max(np.abs(
            Lam[k] - (Q @ X[k] + A.T @ Lam[k + 1])))))
        r_sta = max(r_sta, float(np.max(np.abs(R @ U[k] + B.T @ Lam[k + 1]))))
    r_tra = float(np.linalg.norm(Lam[N] - PN @ X[N]))
    r_ini = float(np.max(np.abs(X[0] - x0)))

    assert r_dyn < TOL_TIGHT, f"动力学残差 = {r_dyn!r}"
    assert r_cos < TOL_TIGHT, f"协态方程残差 = {r_cos!r}"
    assert r_sta < TOL_TIGHT, f"驻点控制残差 = {r_sta!r}"
    assert r_tra < TOL_TIGHT, f"||lam_N - PN x_N|| = {r_tra!r}"
    assert r_ini < TOL_TIGHT

    # 驻点条件的显式解 u_k = -R^{-1} B' lam_{k+1}
    for k in range(N):
        u_pmp = -np.linalg.solve(R, B.T @ Lam[k + 1])
        assert np.allclose(u_pmp, U[k], rtol=0, atol=TOL_TIGHT), f"k = {k}"


def test_single_vs_multiple_shooting_conditioning_at_long_horizon(lip, lqr_2d):
    """长时域 N = 30: 单次打靶 cond_Phi > 1e15 且误差恶化, 多重打靶仍 < 1e-12。"""
    A, B, Q, R = lip["Ad"], lip["Bd"], lqr_2d["Q"], lqr_2d["R"]
    PN = lqr_2d["sp"]["P"]
    x0 = np.array([0.08, -0.35])

    rows = {}
    for N in (10, 30):
        dp = LQ.solve_finite_lqr_dp(A, B, Q, R, PN, x0, N)
        ss = LQ.solve_finite_lqr_pmp_single_shooting(A, B, Q, R, PN, x0, N)
        ms = LQ.solve_finite_lqr_pmp_multiple_shooting(A, B, Q, R, PN, x0, N)
        rows[N] = {
            "cond_Phi": ss["cond_Phi"],
            "growth": ss["growth_factor"],
            "acc_est": ss["accuracy_estimate"],
            "eU_s": float(np.max(np.abs(ss["U"] - dp["U"]))),
            "eU_m": float(np.max(np.abs(ms["U"] - dp["U"]))),
            "eJ_m": abs(ms["J"] - dp["J"]),
            "cond_sys": ms["cond_sys"],
        }

    r30, r10 = rows[30], rows[10]

    # (i) 单次打靶的条件数指数爆炸
    assert r30["cond_Phi"] > 1e15, f"cond_Phi(N=30) = {r30['cond_Phi']!r}"
    assert r30["cond_Phi"] / r10["cond_Phi"] > 1e6
    assert r30["growth"] / r10["growth"] > 1e5

    # (ii) 误差显著恶化, 且量级由 eps * ||Phi|| 解释
    assert r30["eU_s"] > 1e-12, f"err_U(single, N=30) = {r30['eU_s']!r}"
    assert r30["eU_s"] > 1e4 * max(r10["eU_s"], 1e-16)
    assert r30["eU_s"] <= 1e3 * r30["acc_est"]

    # (iii) 多重打靶在同一时域仍是机器精度
    assert r30["eU_m"] < TOL_MACHINE, f"err_U(multi, N=30) = {r30['eU_m']!r}"
    assert r30["eJ_m"] < TOL_MACHINE
    assert r10["eU_m"] < TOL_MACHINE
    assert r30["eU_s"] / max(r30["eU_m"], 1e-300) > 1e6

    # (iv) 多重打靶的系统条件数不随 N 爆炸
    assert r30["cond_sys"] / r10["cond_sys"] < 1e3


# ======================================================================
# 7. 极端参数退化极限
# ======================================================================
@pytest.mark.parametrize("ratio", [1e-8, 1e-10, 1e-12])
def test_degenerate_limit_cheap_control(lip, ratio):
    """r/q -> 0 (控制免费): K -> a/b, lambda_cl -> 0 (无差拍)。"""
    a, b = lip["a"], lip["b"]
    q, r = 1.0, ratio
    an = LQ.dare_analytical_1d(a, b, q, r)

    K_limit = a / b
    err_K = abs(an["K"] - K_limit)
    assert err_K < 1e2 * ratio, (
        f"r/q = {ratio}: K = {an['K']!r} vs a/b = {K_limit!r}")
    assert abs(an["lam_cl"]) < 1e2 * ratio, (
        f"r/q = {ratio}: lambda_cl = {an['lam_cl']!r} 应 -> 0")

    # 数值解法同样逼近该极限
    sp = LQ.dare_scipy(a, b, q, r)
    K_sp = _scalar(sp["K"])
    assert abs(K_sp - K_limit) < 1e2 * ratio
    assert abs(a - b * K_sp) < 1e2 * ratio          # 闭环极点被打到原点

    # 误差随 r/q 线性收敛 (一阶渐近)
    an_10 = LQ.dare_analytical_1d(a, b, q, 10.0 * ratio)
    assert abs(an_10["K"] - K_limit) > 5.0 * err_K


@pytest.mark.parametrize("ratio", [1e8, 1e10, 1e12])
def test_degenerate_limit_expensive_control_unstable_plant(lip, ratio):
    """r/q -> inf 且 |a| > 1: K -> (a^2-1)/(a b), lambda_cl -> 1/a (镜像稳定化)。"""
    a, b = lip["a"], lip["b"]
    assert abs(a) > 1.0, "LIP 必须是开环不稳定的"
    q, r = 1.0, ratio
    an = LQ.dare_analytical_1d(a, b, q, r)

    K_limit = (a ** 2 - 1.0) / (a * b)
    lam_limit = 1.0 / a
    assert abs(an["K"] - K_limit) < 1e-5, (
        f"r/q = {ratio}: K = {an['K']!r} vs (a^2-1)/(a b) = {K_limit!r}")
    assert abs(an["lam_cl"] - lam_limit) < 1e-5, (
        f"r/q = {ratio}: lambda_cl = {an['lam_cl']!r} vs 1/a = {lam_limit!r}")
    assert abs(an["lam_cl"]) < 1.0      # 不稳定极点被 "镜像" 到单位圆内

    sp = LQ.dare_scipy(a, b, q, r)
    K_sp = _scalar(sp["K"])
    assert abs(K_sp - K_limit) < 1e-4
    assert abs((a - b * K_sp) - lam_limit) < 1e-4

    # 收敛是 O(q/r) 的: 把 r 放大 100 倍, 误差再降两个量级
    an_100 = LQ.dare_analytical_1d(a, b, q, 100.0 * ratio)
    assert abs(an_100["lam_cl"] - lam_limit) < abs(an["lam_cl"] - lam_limit)


@pytest.mark.parametrize("a,b", [(0.8, 0.5), (0.5, 1.3), (-0.7, 0.9)])
def test_degenerate_limit_expensive_control_stable_plant(a, b):
    """r/q -> inf 且 |a| < 1: K -> 0, lambda_cl -> a (开环已稳定, 不必控制)。"""
    q = 1.0
    for ratio in (1e8, 1e10, 1e12):
        an = LQ.dare_analytical_1d(a, b, q, ratio)
        assert abs(an["K"]) < 1e-4, (
            f"a = {a}, r/q = {ratio}: K = {an['K']!r} 应 -> 0")
        assert abs(an["lam_cl"] - a) < 1e-4, (
            f"a = {a}, r/q = {ratio}: lambda_cl = {an['lam_cl']!r} 应 -> a")
        assert abs(an["lam_cl"]) < 1.0

    # 极限处的 Riccati 解退化为 Lyapunov 解 p -> q / (1 - a^2)。
    # 注: r 不能取到 1e12 以上 —— 闭式二次根公式里 -beta + sqrt(beta^2 + 4b^2qr)
    # 会发生灾难性相消, 在 r = 1e14 处 p 本身只剩 ~3 位有效数字。
    an_inf = LQ.dare_analytical_1d(a, b, q, 1e8)
    assert abs(an_inf["p"] - q / (1.0 - a ** 2)) < 1e-6

    # b = 0 (完全无驱动) 的退化分支: p = q/(1-a^2), K = 0, lam_cl = a
    an_b0 = LQ.dare_analytical_1d(a, 0.0, q, 1.0)
    assert abs(an_b0["p"] - q / (1.0 - a ** 2)) < 1e-14
    assert an_b0["K"] == 0.0
    assert abs(an_b0["lam_cl"] - a) < 1e-15

    # |a| >= 1 且 b = 0 不可镇定, 必须报错
    with pytest.raises(ValueError):
        LQ.dare_analytical_1d(1.5, 0.0, q, 1.0)


# ======================================================================
# 8. 约束 MPC 与无约束等价性 + SymPy 符号验证
# ======================================================================
def test_mpc_unconstrained_equals_infinite_horizon_dlqr(mpc_setup):
    """无约束 + Pf = P_DARE: 有限时域 MPC 首步控制 == 无限时域 DLQR (< 1e-8)。"""
    s = mpc_setup
    A, B, Q, R, Pf, x0, Np = (s["A"], s["B"], s["Q"], s["R"], s["Pf"],
                              s["x0"], s["Np"])

    mpc = LQ.solve_constrained_mpc(A, B, Q, R, Pf, x0, Np, -1e6, 1e6)
    assert mpc["success"], mpc["message"]

    u0_dlqr = _scalar(-(s["K_dare"] @ x0))
    err = abs(float(mpc["u0"][0]) - u0_dlqr)
    assert err < TOL_MPC_LQR, (
        f"u0_MPC = {mpc['u0'][0]!r} vs -K_dare x0 = {u0_dlqr!r}, |err| = {err!r}")

    # 与同一时域的 DP 解一致
    dp = LQ.solve_finite_lqr_dp(A, B, Q, R, Pf, x0, Np)
    assert abs(float(mpc["u0"][0]) - dp["U"][0, 0]) < TOL_MPC_LQR
    assert abs(mpc["J_opt"] - dp["J"]) / abs(dp["J"]) < 1e-6

    # Pf = P_DARE 是 Riccati 递推的不动点 => 整条时域都用同一个 DLQR 增益
    assert float(np.max(np.abs(dp["P_seq"] - Pf))) < TOL_MACHINE
    u_dlqr_all = -(s["K_dare"] @ dp["X"][:-1].T).T
    assert float(np.max(np.abs(dp["U"] - u_dlqr_all))) < TOL_MACHINE

    # 无约束时没有任何边界被激活
    assert mpc["max_violation"] < 1e-9
    assert mpc["n_active"] == 0


def test_box_constrained_mpc_feasibility_and_pgd_cross_check(mpc_setup):
    """盒约束 MPC: 严格满足约束, 且与手写 FISTA (solve_box_qp_pgd) 交叉一致。"""
    s = mpc_setup
    A, B, Q, R, Pf, x0, Np, ub = (s["A"], s["B"], s["Q"], s["R"], s["Pf"],
                                  s["x0"], s["Np"], s["u_box"])

    mpc = LQ.solve_constrained_mpc(A, B, Q, R, Pf, x0, Np, -ub, ub)
    assert mpc["success"], mpc["message"]

    # (i) 严格满足盒约束
    U = mpc["U_opt"].ravel()
    assert U.shape == (Np,)
    assert float(np.max(U - ub)) <= 1e-9, f"上界被突破: {U.max()!r}"
    assert float(np.max(-ub - U)) <= 1e-9, f"下界被突破: {U.min()!r}"
    assert mpc["max_violation"] < 1e-9
    assert mpc["violation_box"] < 1e-9
    assert mpc["n_active"] > 0, "该初值下约束应当是激活的 (否则测试没有意义)"

    # (ii) 与手写投影梯度 / FISTA + 主动集抛光交叉一致
    pgd = LQ.solve_box_qp_pgd(mpc["H"], mpc["f"], mpc["lb"], mpc["ub"],
                              max_iter=20000)
    assert pgd["kkt_residual"] < 1e-9, (
        f"FISTA+抛光的投影梯度 KKT 残差 = {pgd['kkt_residual']!r}")
    assert pgd["kkt_residual"] <= pgd["kkt_residual_fista"]
    assert pgd["n_active"] == mpc["n_active"]      # 两法识别出同一个主动集

    con = LQ.condense_prediction(A, B, Q, R, Pf, x0, Np)
    J_pgd = pgd["J"] + con["c"]
    assert abs(mpc["J_opt"] - J_pgd) < 1e-9, (
        f"J_SLSQP = {mpc['J_opt']!r} vs J_FISTA = {J_pgd!r}")
    assert float(np.max(np.abs(U - pgd["z"]))) < TOL_QP_CROSS
    assert np.all(pgd["z"] <= ub + 1e-9) and np.all(pgd["z"] >= -ub - 1e-9)

    # (iii) 约束必然使代价不低于无约束最优
    mpc_free = LQ.solve_constrained_mpc(A, B, Q, R, Pf, x0, Np, -1e6, 1e6)
    assert mpc["J_opt"] >= mpc_free["J_opt"] - 1e-9

    # (iv) 耦合状态-输入约束 (摩擦锥) 同样严格满足
    omega = LQ.lip_discrete_matrices(0.1, 0.8)["omega"]
    mu, g = 0.17, 9.81
    C_x = np.array([[omega ** 2, 0.0], [-omega ** 2, 0.0]])
    C_u = np.array([[-omega ** 2], [omega ** 2]])
    d_cone = np.array([mu * g, mu * g])
    cone = LQ.solve_constrained_mpc(A, B, Q, R, Pf, x0, Np, -ub, ub,
                                    state_u_ineq=(C_x, C_u, d_cone))
    assert cone["success"], cone["message"]
    assert cone["max_violation"] < 1e-9
    assert cone["violation_coupled"] < 1e-9
    worst_cone = float(np.max([
        abs(omega ** 2 * (cone["X_opt"][k, 0] - cone["U_opt"][k, 0]))
        for k in range(Np)]))
    assert worst_cone <= mu * g + 1e-9
    assert cone["J_opt"] >= mpc["J_opt"] - 1e-9


def test_symbolic_derivation_all_verified(symbolic_report):
    """``symbolic_derivation.json``: verified == True 且 93/93 符号检验全通。"""
    rep = symbolic_report
    assert rep["verified"] is True, "顶层 verified 标志不为 True"

    meta = rep["meta"]
    assert meta["all_verified"] is True
    assert meta["n_checks"] == 93, f"n_checks = {meta['n_checks']}, 期望 93"
    assert meta["n_passed"] == 93, f"n_passed = {meta['n_passed']}, 期望 93"
    assert meta["n_passed"] == meta["n_checks"]
    assert meta["n_sections"] == 7
    assert meta["n_formulas"] == 79

    # 逐节求和必须复现 93/93
    sections = rep["items"]
    assert len(sections) == meta["n_sections"]
    total_checks = sum(sec["n_checks"] for sec in sections)
    total_passed = sum(sec["n_passed"] for sec in sections)
    assert total_checks == 93, f"逐节 n_checks 求和 = {total_checks}"
    assert total_passed == 93, f"逐节 n_passed 求和 = {total_passed}"
    assert sum(len(sec["checks"]) for sec in sections) == 93
    assert sum(len(sec["formulas"]) for sec in sections) == meta["n_formulas"]


def test_symbolic_derivation_every_check_and_formula_passed(symbolic_report):
    """逐条检验: 每个 check 与每条公式的 verified 均为 True, 残差化简到零。"""
    failures = []
    n_checks = n_formulas = 0

    for sec in symbolic_report["items"]:
        assert sec["verified"] is True, f"第 {sec['id']} 节未通过"
        assert sec["n_passed"] == sec["n_checks"] == len(sec["checks"])

        for chk in sec["checks"]:
            n_checks += 1
            if chk.get("verified") is not True:
                failures.append(f"section {sec['id']} / check {chk['name']}")
            # 每条检验都必须是 "残差符号化简为零" 或通过数值抽查
            if not (chk.get("simplified_to_zero") is True
                    or chk.get("numeric_spotcheck") is True):
                failures.append(
                    f"section {sec['id']} / check {chk['name']}: 无零残差证据")
            assert chk.get("claim_latex"), chk["name"]

        for frm in sec["formulas"]:
            n_formulas += 1
            if frm.get("verified") is not True:
                failures.append(f"section {sec['id']} / formula {frm['name']}")
            assert frm.get("kind") in ("definition", "verified_result")
            assert frm.get("latex"), frm["name"]

    assert not failures, f"未通过的符号检验: {failures}"
    assert n_checks == 93, f"实际逐条 check 数 = {n_checks}"
    assert n_formulas == 79, f"实际逐条公式数 = {n_formulas}"
