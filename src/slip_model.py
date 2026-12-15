"""Nonlinear SLIP hybrid dynamics + exact Poincare linearization about a periodic orbit.

四足机器人单腿落脚点规划 (SLIP / spring-loaded inverted pendulum) 的完整建模模块。

======================================================================
1. 坐标系与状态
======================================================================
全局惯性系: x 水平向前 (m), y 竖直向上 (m)。质点状态

        q = [x, y, vx, vy]^T

本步的地面高度 y_ground = dy_ground (地形扰动)。上一步最高点处地面取 y = 0,
因此输入 y_apex 是 "相对上一步地面" 的最高点高度, 输出 y_apex_next 是
"相对本步新地面" 的最高点高度 (y_apex_rel = y_apex_abs - y_ground)。

======================================================================
2. 混合动力学 (flight -> stance -> flight)
======================================================================
(a) 腾空相 (flight):

        ddx = 0,    ddy = -g

(b) 着地事件 (touchdown), 着地角 alpha > 0 表示足端在质心 *前方*:

        y - y_ground = l0 * cos(alpha),      vy < 0
        x_f = x_td + l0 * sin(alpha)         (足端落点, 支撑相内固定)

(c) 支撑相 (stance), 以足端 (x_f, y_ground) 为基准:

        dx = x - x_f,  dy = y - y_ground,  l = sqrt(dx^2 + dy^2)
        ldot = (dx*vx + dy*vy) / l

    双线性刚度 (压缩 / 蹬伸):

        k_eff = k            if ldot <= 0   (压缩段)
        k_eff = k + dk       if ldot >  0   (蹬伸段)

    单边 (unilateral) 弹簧力, 腿只能推不能拉:

        Fs = max(0, k_eff * (l0 - l))
        Fx = Fs * dx / l,   Fz = Fs * dy / l
        ddx = Fx / m,       ddy = Fz / m - g

    等价紧凑形式 (本模块实现与求导都用它):

        a(l) = (k_eff/m) * (l0/l - 1)   =>   ddx = a*dx,  ddy = a*dy - g

    dk = 0 时支撑相力只依赖位置 => 系统严格保守, 机械能 + 弹性势能守恒。
    dk > 0 时在蹬伸段注入能量, 注入量解析值为

        Delta_E = 0.5 * dk * (l0 - l_min)^2

(d) 离地事件 (liftoff):

        l = l0   且   ldot > 0

(e) 离地后腾空到下一最高点 (vy = 0)。

腿的方向角 (足端 -> 质心 相对竖直方向), 统一定义为

        theta = atan2(-dx, dy)      <=>      tan(theta) = -dx/dy

着地瞬间 dx = -l0 sin(alpha), dy = l0 cos(alpha) => theta_td = +alpha。
离地瞬间质心在足端 *前方* (dx > 0) => theta_lo < 0 (腿向后倾)。
所需摩擦系数 (单边弹簧力沿腿轴, 故恒成立):

        |Fx / Fz| = |dx / dy| = |tan(theta)|

======================================================================
3. Poincare 截面与降维
======================================================================
取截面 Sigma = {vy = 0, 下降前的最高点}。x 是可略坐标 (ignorable),
故约化状态与控制

        z = [y_apex, vx]^T  (2x1),    u = alpha  (1x1)
        z_{k+1} = P(z_k, u_k)

关键: 支撑相动力学只依赖相对坐标 xi = [dx, dy, vx, vy], 而输出
y_apex_next = dy + vy^2/(2g) 与 vx_next = vx 都是腾空相的 *不变量*,
因此整条链路都可以在 xi 中闭合, 完全不需要 x。

(i) 解析着地偏导 (apex -> touchdown, 含事件时间变分):

        t1 = sqrt(2*(y_apex - y_ground - l0*cos(alpha)) / g)
        xi_td = [-l0*sin(alpha), l0*cos(alpha), vx, -g*t1]^T

        S0z = d xi_td / d z = [[0, 0], [0, 0], [0, 1], [-1/t1, 0]]
        S0u = d xi_td / d alpha
            = [-l0*cos(alpha), -l0*sin(alpha), 0, -l0*sin(alpha)/t1]^T

(ii) 支撑相变分方程 (state transition matrix):

        Phi' = A_f(xi(t)) Phi,   Phi(0) = I4

    其中 (c = (k_eff/m)*l0/l^3, a = (k_eff/m)*(l0/l - 1))

        A_f = [[0, 0, 1, 0],
               [0, 0, 0, 1],
               [a - c*dx^2,  -c*dx*dy, 0, 0],
               [-c*dx*dy,  a - c*dy^2, 0, 0]]

(iii) 离地事件的精确 Saltation / 截面投影修正:

        g_lo(xi) = l - l0,   grad_g = [dx/l0, dy/l0, 0, 0]^T
        f_lo = f_stance(xi_lo) = [vx_lo, vy_lo, 0, -g]^T   (离地时 Fs = 0!)

        E_s = Phi - f_lo (grad_g^T Phi) / (grad_g^T f_lo)

(iv) 离地 -> 下一最高点的解析投影 (用腾空相不变量, 与时间无关):

        D = d[y_apex_next, vx_next] / d xi_lo
          = [[0, 1, 0, vy_lo/g],
             [0, 0, 1, 0]]

        A_P = D E_s S0z  (2x2),     B_P = D E_s S0u  (2x1)

*** 对照纠错要点 ***
本模块同时输出 "忽略离地事件修正" (E_s_no_salt = Phi) 的矩阵
A_P_no_salt / B_P_no_salt。结论是可以解析证明的:

        D f_lo = [1*vy_lo + (vy_lo/g)*(-g),  0] = [0, 0]^T

即腾空相不变量 (y_apex, vx) 沿腾空向量场的李导数为零, 于是
D (E_s - Phi) = -(D f_lo)(grad_g^T Phi)/(grad_g^T f_lo) = 0 恒成立。
所以对 *这个* apex-to-apex 截面, 离地 saltation 修正恰好被投影 D 零化,
A_P_no_salt == A_P (机器精度)。注意 E_s != Phi 本身 (差一个秩 1 项),
这意味着:
  - 若截面取在离地面 (如研究 4D monodromy / 离地状态), 修正 *不可省略*;
  - 若像这里取最高点截面, 修正是恒等的 —— 二者都由本模块数值验证。
另一方面, *着地* 侧的事件时间变分 (S0z 里的 -1/t1 项) 绝不能漏,
漏掉它 A_P 会彻底错 (本模块的有限差分交叉验证可以立刻抓出来)。

======================================================================
4. 能量结构
======================================================================
最高点处总能量 E = m g y_apex + 0.5 m vx^2, 故

        w_E = [m*g, m*vx_star]

是 A_P 的左特征向量, 特征值 1 (dk = 0, 平地):

        w_E A_P = w_E,     w_E B_P = 0

于是 2D 系统不可控 (rank[B_P, A_P B_P] = 1): 落脚点只能在等能量流形内
重新分配能量。等能量流形的切空间 ker(w_E) = span{p}, p = [-vx/g, 1]^T,
降维 1D 线性化

        d vx_{k+1} = a_P d vx_k + b_P d alpha_k

其中 a_P 必等于 A_P 的非单位特征值 (本模块验证)。
要得到 2D 全可控, 必须加第二个输入 —— 本模块用蹬伸刚度 dk
(linearize_actuated_slip)。

======================================================================
5. 三级对照 (triple cross-check)
======================================================================
  1) simulate_step_rk4    : 手写经典 RK4 + 二分事件定位 (残差 < 1e-12)
  2) simulate_step_scipy  : solve_ivp(DOP853, rtol=1e-12, atol=1e-14, events)
  3) 解析/变分 linearization  vs  中心有限差分 linearization

直接运行本文件会跑完整自检:
    .venv/bin/python src/slip_model.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

__all__ = [
    "SLIPParams",
    "simulate_step_rk4",
    "simulate_step_scipy",
    "find_periodic_orbit",
    "linearize_poincare_saltation",
    "linearize_poincare_fd",
    "energy_manifold_reduction",
    "linearize_actuated_slip",
    "scan_passive_stability",
]


# ======================================================================
# 1. Parameters
# ======================================================================
@dataclass(frozen=True)
class SLIPParams:
    """SLIP 模型物理参数 (SI 单位)。"""

    m: float = 10.0          # kg      质心质量
    g: float = 9.81          # m/s^2   重力加速度
    l0: float = 0.50         # m       腿自然长度
    k: float = 4000.0        # N/m     腿刚度 (压缩段)
    y_apex_star: float = 0.58  # m     标称最高点高度 (相对地面)
    vx_star: float = 2.0     # m/s     标称水平速度

    # ---- derived ----
    @property
    def omega0(self) -> float:
        """腿的无阻尼固有频率 sqrt(k/m) [rad/s]。"""
        return math.sqrt(self.k / self.m)

    @property
    def l_static(self) -> float:
        """静态站立时的腿长 l0 - m g / k [m]。"""
        return self.l0 - self.m * self.g / self.k

    @property
    def k_rel(self) -> float:
        """无量纲相对刚度 k*l0/(m*g)。"""
        return self.k * self.l0 / (self.m * self.g)

    @property
    def froude(self) -> float:
        """Froude 数 vx_star^2/(g*l0)。"""
        return self.vx_star ** 2 / (self.g * self.l0)


# ======================================================================
# 2. Hand-written RK4 + bisection event location
# ======================================================================
def _rk4_step(deriv: Callable[[tuple], tuple], s: tuple, h: float) -> tuple:
    """经典四阶 Runge-Kutta 单步 (作用在任意长度的 float tuple 上)。"""
    k1 = deriv(s)
    s2 = tuple(a + 0.5 * h * b for a, b in zip(s, k1))
    k2 = deriv(s2)
    s3 = tuple(a + 0.5 * h * b for a, b in zip(s, k2))
    k3 = deriv(s3)
    s4 = tuple(a + h * b for a, b in zip(s, k3))
    k4 = deriv(s4)
    h6 = h / 6.0
    return tuple(
        a + h6 * (b + 2.0 * c + 2.0 * d + e)
        for a, b, c, d, e in zip(s, k1, k2, k3, k4)
    )


def _bisect_event(
    deriv: Callable[[tuple], tuple],
    s: tuple,
    h_full: float,
    ev: Callable[[tuple], float],
    tol: float = 1e-15,
    max_iter: int = 100,
) -> Tuple[float, tuple, float]:
    """在一个 RK4 步长内用二分法精确定位事件 ev(s) = 0 的上穿时刻。

    返回 (h_event, s_event, |residual|)。始终从 *步前* 状态 s 出发做一个
    长度为 h 的 RK4 步, 因此结果对参数是光滑的 (有限差分友好)。
    """
    lo, hi = 0.0, h_full
    s_best, res_best, h_best = None, float("inf"), 0.5 * h_full
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        s_mid = _rk4_step(deriv, s, mid)
        v = ev(s_mid)
        if abs(v) < res_best:
            s_best, res_best, h_best = s_mid, abs(v), mid
        if v > 0.0:
            hi = mid
        else:
            lo = mid
        if res_best < tol or (hi - lo) < 1e-18 * max(h_full, 1.0):
            break
    return h_best, s_best, res_best


def _flow_rk4(
    deriv: Callable[[tuple], tuple],
    s0: tuple,
    dt: float,
    t_max: float,
    event: Callable[[tuple], float],
    arm: Optional[Callable[[tuple], bool]] = None,
    guard: Optional[Callable[[tuple], bool]] = None,
    rec: Optional[Callable[[float, tuple], None]] = None,
    watch: Optional[Dict[str, Callable[[tuple], float]]] = None,
    ev_tol: float = 1e-15,
) -> dict:
    """定步长 RK4 积分直到 ``event`` 上穿零 (negative -> positive)。

    Parameters
    ----------
    arm   : 可选的 "武装" 条件。事件只有在 arm(s) 曾为真之后才被检测
            (用于 l - l0 这种在 t = 0 处恰好为零的守卫函数)。
    guard : 失败守卫 (如质心触地), 返回 True 则中止。
    rec   : 轨迹记录回调。
    watch : {name: fn} 额外的非终止事件 (任意方向过零), 同样用二分精确定位,
            记录第一次过零的 (t, s)。

    Returns
    -------
    dict with keys: status, t, s, ev_res, watch
    """
    t = 0.0
    s = tuple(s0)
    g = event(s)
    armed = arm is None or bool(arm(s))
    w_fns = watch or {}
    w_prev = {nm: fn(s) for nm, fn in w_fns.items()}
    w_hit: Dict[str, Tuple[float, tuple, float]] = {}
    if rec is not None:
        rec(t, s)
    n_max = int(math.ceil(t_max / dt)) + 16

    for _ in range(n_max):
        if not armed and arm(s):
            armed = True
        s_new = _rk4_step(deriv, s, dt)
        g_new = event(s_new)

        # --- extra (non-terminating) watch events, located by bisection ---
        for nm, fn in w_fns.items():
            if nm in w_hit:
                continue
            v_new = fn(s_new)
            v_old = w_prev[nm]
            if v_old == 0.0 or (v_old < 0.0) == (v_new < 0.0):
                w_prev[nm] = v_new
                continue
            sgn = 1.0 if v_new > v_old else -1.0  # orient to an up-crossing
            h_w, s_w, res_w = _bisect_event(
                deriv, s, dt, lambda q, f=fn, c=sgn: c * f(q), tol=ev_tol
            )
            w_hit[nm] = (t + h_w, s_w, res_w)
            w_prev[nm] = v_new

        if armed and g <= 0.0 < g_new:
            h_ev, s_ev, res = _bisect_event(deriv, s, dt, event, tol=ev_tol)
            if rec is not None:
                rec(t + h_ev, s_ev)
            return {
                "status": "event",
                "t": t + h_ev,
                "s": s_ev,
                "ev_res": res,
                "watch": w_hit,
            }

        if guard is not None and guard(s_new):
            return {"status": "guard", "t": t + dt, "s": s_new,
                    "ev_res": float("nan"), "watch": w_hit}

        t += dt
        s = s_new
        g = g_new
        if rec is not None:
            rec(t, s)

    return {"status": "timeout", "t": t, "s": s,
            "ev_res": float("nan"), "watch": w_hit}


# ======================================================================
# 3. Vector fields
# ======================================================================
def _make_flight_deriv(p: SLIPParams):
    """腾空相 RHS, 状态 (x, y, vx, vy, J); J = int (y - y_ref) dt 不在腾空相累积。"""
    g = p.g

    def deriv(s: tuple) -> tuple:
        return (s[2], s[3], 0.0, -g, 0.0)

    return deriv


def _make_stance_deriv(p: SLIPParams, xf: float, yg: float, dk: float,
                       branch: Optional[int] = None):
    """支撑相 RHS, 状态 (x, y, vx, vy, J), dJ/dt = y - y_ground。

    branch : None 表示按 ldot 自动选择刚度分支; 0 强制压缩段 (k);
             1 强制蹬伸段 (k + dk)。强制分支用于把积分区间在
             最大压缩时刻精确切开, 避免不连续被积函数降低精度。
    """
    m, g, l0, k = p.m, p.g, p.l0, p.k

    def deriv(s: tuple) -> tuple:
        x, y, vx, vy, _ = s
        dx = x - xf
        dy = y - yg
        l = math.sqrt(dx * dx + dy * dy)
        if branch is None:
            ldot = (dx * vx + dy * vy) / l
            keff = k + dk if ldot > 0.0 else k
        else:
            keff = k + dk if branch == 1 else k
        comp = l0 - l
        a = (keff * comp) / (m * l) if comp > 0.0 else 0.0
        return (vx, vy, a * dx, a * dy - g, dy)

    return deriv


def _leg_state(p: SLIPParams, s: Sequence[float], xf: float, yg: float):
    """返回 (dx, dy, l, ldot)。"""
    dx = s[0] - xf
    dy = s[1] - yg
    l = math.sqrt(dx * dx + dy * dy)
    ldot = (dx * s[2] + dy * s[3]) / l
    return dx, dy, l, ldot


def _spring_force(p: SLIPParams, l: float, ldot: float, dk: float) -> float:
    """单边弹簧轴向力 Fs = max(0, k_eff (l0 - l))。"""
    keff = p.k + dk if ldot > 0.0 else p.k
    comp = p.l0 - l
    return keff * comp if comp > 0.0 else 0.0


def _energy(p: SLIPParams, s: Sequence[float], xf: Optional[float],
            yg: float, dk: float, in_stance: bool) -> float:
    """总能量 = 动能 + 重力势能(绝对 y) + 弹性势能 (分支局部 k_eff)。"""
    ke = 0.5 * p.m * (s[2] * s[2] + s[3] * s[3])
    pe = p.m * p.g * s[1]
    el = 0.0
    if in_stance and xf is not None:
        _, _, l, ldot = _leg_state(p, s, xf, yg)
        keff = p.k + dk if ldot > 0.0 else p.k
        comp = p.l0 - l
        if comp > 0.0:
            el = 0.5 * keff * comp * comp
    return ke + pe + el


# ======================================================================
# 4. Result assembly (shared by both integrators)
# ======================================================================
_FAIL_KEYS = (
    "y_apex_next", "vx_next", "alpha_td", "theta_lo",
    "T_flight1", "T_stance", "T_flight2", "T_step",
    "y_min", "l_min", "max_compression_ratio",
    "Fz_max", "Fz_min", "max_friction_ratio",
    "td_friction_ratio", "lo_friction_ratio",
    "E_init", "E_final", "rel_energy_err", "z0_mean",
)


def _failed(reason: str, **extra) -> dict:
    out = {"ok": False, "fail_reason": reason, "traj": None}
    for key in _FAIL_KEYS:
        out[key] = float("nan")
    out.update(extra)
    return out


def _stance_samples_metrics(p: SLIPParams, xf: float, yg: float, dk: float,
                            ts: List[float], ss: List[tuple]) -> dict:
    """在支撑相采样点上计算力 / 摩擦 / 压缩等诊断量, 并构造轨迹列。"""
    l_arr, fx_arr, fz_arr, mu_arr = [], [], [], []
    for s in ss:
        dx, dy, l, ldot = _leg_state(p, s, xf, yg)
        fs = _spring_force(p, l, ldot, dk)
        fx = fs * dx / l
        fz = fs * dy / l
        l_arr.append(l)
        fx_arr.append(fx)
        fz_arr.append(fz)
        # 力沿腿轴 => |Fx/Fz| = |dx/dy| (在 Fs -> 0 的端点上取几何极限)
        mu_arr.append(abs(dx) / dy if dy > 0.0 else float("inf"))
    return {
        "l": np.asarray(l_arr),
        "Fx": np.asarray(fx_arr),
        "Fz": np.asarray(fz_arr),
        "mu": np.asarray(mu_arr),
        "l_min_grid": min(l_arr),
        "y_min_grid": min(s[1] for s in ss) - yg,
        "Fz_max": max(fz_arr),
        "Fz_min": min(fz_arr),
        "max_friction_ratio": max(mu_arr),
    }


def _assemble(
    p: SLIPParams,
    alpha: float,
    dk: float,
    yg: float,
    y_apex: float,
    vx_apex: float,
    xf: float,
    t1: float,
    s_td: tuple,
    t_st: float,
    s_lo: tuple,
    t2: float,
    s_apex: tuple,
    z0_mean: float,
    sm: dict,
    l_min_exact: Optional[float],
    y_min_exact: Optional[float],
    t_mc: Optional[float],
    traj: Optional[dict],
    ev_res: dict,
    method: str,
) -> dict:
    """把一步仿真的全部结果打包成统一的 dict。"""
    dx_lo, dy_lo, l_lo, ldot_lo = _leg_state(p, s_lo, xf, yg)
    theta_lo = math.atan2(-dx_lo, dy_lo)

    l_min = sm["l_min_grid"] if l_min_exact is None else l_min_exact
    y_min = sm["y_min_grid"] if y_min_exact is None else y_min_exact

    E_init = _energy(p, (0.0, y_apex, vx_apex, 0.0, 0.0), None, yg, dk, False)
    E_final = _energy(p, s_apex, None, yg, dk, False)

    return {
        "ok": True,
        "fail_reason": None,
        "method": method,
        # --- Poincare map output ---
        "y_apex_next": s_apex[1] - yg,         # 相对 *本步新地面*
        "vx_next": s_apex[2],
        # --- 事件角度 ---
        "alpha_td": alpha,
        "theta_lo": theta_lo,                   # 离地角, 向后倾为负
        # --- 时间 ---
        "T_flight1": t1,
        "T_stance": t_st,
        "T_flight2": t2,
        "T_step": t1 + t_st + t2,
        "duty_factor": t_st / (t1 + t_st + t2),
        "t_max_compression": t_mc,
        # --- 几何 / 力 ---
        "y_min": y_min,                         # 支撑相最低质心高度 (相对地面)
        "l_min": l_min,
        "max_compression_ratio": (p.l0 - l_min) / p.l0,
        "Fz_max": sm["Fz_max"],
        "Fz_min": sm["Fz_min"],                 # 单边弹簧 => 应 >= 0
        "Fz_max_bw": sm["Fz_max"] / (p.m * p.g),  # 以体重归一化
        "max_friction_ratio": sm["max_friction_ratio"],
        "td_friction_ratio": abs(math.tan(alpha)),
        "lo_friction_ratio": abs(math.tan(theta_lo)),
        # --- 能量 ---
        "E_init": E_init,
        "E_final": E_final,
        "rel_energy_err": (E_final - E_init) / E_init,
        "E_inject": E_final - E_init,
        "E_inject_theory": 0.5 * dk * (p.l0 - l_min) ** 2,
        # --- 其它 ---
        "z0_mean": z0_mean,                     # 支撑相时间平均质心高度 (相对地面)
        "x_foot": xf,
        "vx_td": s_td[2], "vy_td": s_td[3],
        "vx_lo": s_lo[2], "vy_lo": s_lo[3],
        "dx_lo": dx_lo, "dy_lo": dy_lo,
        "l_lo_err": l_lo - p.l0,
        "ldot_lo": ldot_lo,
        "event_residuals": ev_res,
        "traj": traj,
    }


# ======================================================================
# 5. Integrator #1: hand-written RK4 + bisection events
# ======================================================================
def simulate_step_rk4(
    y_apex: float,
    vx: float,
    alpha: float,
    params: SLIPParams,
    dk: float = 0.0,
    dy_ground: float = 0.0,
    dt: float = 2e-4,
    record_traj: bool = True,
) -> dict:
    """apex -> apex 单步仿真 (手写 RK4 + 二分事件定位)。

    Parameters
    ----------
    y_apex : 最高点高度 (相对 *上一步* 地面 y = 0) [m]
    vx     : 最高点水平速度 [m/s]
    alpha  : 着地角 [rad], > 0 表示足端在质心前方
    dk     : 蹬伸段附加刚度 [N/m], 0 => 严格保守
    dy_ground : 本步地面高度 (地形扰动) [m]
    dt     : RK4 固定步长 [s]

    Notes
    -----
    腾空相的向量场是常值加速度, RK4 对其 *精确* (四阶方法积分 <=4 次多项式
    无截断误差), 因此 dt 只影响支撑相精度与轨迹分辨率。
    """
    p = params
    yg = float(dy_ground)
    ca, sa = math.cos(alpha), math.sin(alpha)
    y_td_target = yg + p.l0 * ca

    if not (0.0 < alpha < 0.5 * math.pi):
        return _failed("alpha out of range (0, pi/2)")
    if y_apex <= y_td_target + 1e-12:
        return _failed("apex below touchdown height (no flight phase)")

    rec_t: List[float] = []
    rec_s: List[tuple] = []
    rec_ph: List[int] = []
    st_t: List[float] = []
    st_s: List[tuple] = []

    # ---------------- phase 1: flight (apex -> touchdown) ----------------
    f_fl = _make_flight_deriv(p)
    s0 = (0.0, float(y_apex), float(vx), 0.0, 0.0)

    def rec1(t, s):
        rec_t.append(t); rec_s.append(s); rec_ph.append(0)

    r1 = _flow_rk4(
        f_fl, s0, dt,
        t_max=2.0 * math.sqrt(2.0 * max(y_apex - yg, p.l0) / p.g) + 1.0,
        event=lambda s: y_td_target - s[1],
        rec=rec1 if record_traj else None,
    )
    if r1["status"] != "event":
        return _failed(f"flight1 {r1['status']}")
    t1, s_td = r1["t"], r1["s"]
    if s_td[3] >= 0.0:
        return _failed("touchdown with vy >= 0")

    # ---------------- phase 2: stance ----------------
    # 支撑相在 *最大压缩时刻* (ldot = 0) 被精确切成两段, 每段强制一个刚度
    # 分支。这样即使 dk != 0 (向量场在该时刻跳变) RK4 也保持四阶精度 ——
    # 否则跨越间断的那一步会引入 O(dt*dk) 的误差, 直接污染 d/d(dk) 灵敏度。
    xf = s_td[0] + p.l0 * sa
    s_st0 = (s_td[0], s_td[1], s_td[2], s_td[3], 0.0)

    def _l_of(s):
        dx = s[0] - xf; dy = s[1] - yg
        return math.sqrt(dx * dx + dy * dy)

    def _ldot_of(s):
        dx = s[0] - xf; dy = s[1] - yg
        return (dx * s[2] + dy * s[3]) / math.sqrt(dx * dx + dy * dy)

    t_off = 0.0

    def rec2(t, s):
        st_t.append(t_off + t); st_s.append(s)
        if record_traj:
            rec_t.append(t1 + t_off + t); rec_s.append(s); rec_ph.append(1)

    t_max_st = 4.0 * math.pi / p.omega0 + 1.0
    crash = lambda s: (s[1] - yg) <= 1e-3           # noqa: E731  质心触地
    low_watch = {"lowest": lambda s: s[3]}          # vy = 0 (精确最低点)

    # -- segment A: touchdown -> max compression (刚度 k) --
    r2a = _flow_rk4(_make_stance_deriv(p, xf, yg, dk, branch=0), s_st0, dt,
                    t_max=t_max_st, event=_ldot_of, guard=crash, rec=rec2,
                    watch=low_watch)
    if r2a["status"] != "event":
        return _failed(f"stance(compression) {r2a['status']}")
    t_mc, s_mc = r2a["t"], r2a["s"]
    l_min_exact = _l_of(s_mc)

    # -- segment B: max compression -> liftoff (刚度 k + dk) --
    t_off = t_mc
    r2b = _flow_rk4(_make_stance_deriv(p, xf, yg, dk, branch=1), s_mc, dt,
                    t_max=t_max_st, event=lambda s: _l_of(s) - p.l0,
                    guard=crash, rec=rec2, watch=low_watch)
    if r2b["status"] != "event":
        return _failed(f"stance(extension) {r2b['status']}")
    t_st, s_lo = t_mc + r2b["t"], r2b["s"]

    if _ldot_of(s_lo) <= 0.0:
        return _failed("liftoff with ldot <= 0")
    if s_lo[3] <= 0.0:
        return _failed("liftoff with vy <= 0 (no subsequent apex)")
    z0_mean = s_lo[4] / t_st

    y_min_exact = None
    if "lowest" in r2a["watch"]:
        y_min_exact = r2a["watch"]["lowest"][1][1] - yg
    elif "lowest" in r2b["watch"]:
        y_min_exact = r2b["watch"]["lowest"][1][1] - yg

    sm = _stance_samples_metrics(p, xf, yg, dk, st_t, st_s)
    r2 = {"ev_res": max(r2a["ev_res"], r2b["ev_res"])}

    # ---------------- phase 3: flight (liftoff -> next apex) ----------------
    def rec3(t, s):
        rec_t.append(t1 + t_st + t); rec_s.append(s); rec_ph.append(2)

    r3 = _flow_rk4(
        f_fl, s_lo, dt,
        t_max=2.0 * s_lo[3] / p.g + 1.0,
        event=lambda s: -s[3],                   # vy: + -> 0 (上穿 -vy)
        rec=rec3 if record_traj else None,
    )
    if r3["status"] != "event":
        return _failed(f"flight2 {r3['status']}")
    t2, s_apex = r3["t"], r3["s"]

    traj = None
    if record_traj:
        traj = _build_traj(p, rec_t, rec_s, rec_ph, xf, yg, dk)

    return _assemble(
        p, alpha, dk, yg, y_apex, vx, xf, t1, s_td, t_st, s_lo, t2, s_apex,
        z0_mean, sm, l_min_exact, y_min_exact, t_mc, traj,
        ev_res={"touchdown": r1["ev_res"], "liftoff": r2["ev_res"],
                "apex": r3["ev_res"]},
        method="rk4",
    )


def _build_traj(p: SLIPParams, ts, ss, phs, xf, yg, dk) -> dict:
    """把记录的采样点整理成轨迹字典。"""
    n = len(ts)
    out = {key: np.empty(n) for key in
           ("t", "x", "y", "vx", "vy", "l", "Fx", "Fz", "friction_ratio", "E")}
    out["phase"] = np.asarray(phs, dtype=int)
    for i, (t, s, ph) in enumerate(zip(ts, ss, phs)):
        in_st = ph == 1
        dx = s[0] - xf
        dy = s[1] - yg
        l = math.sqrt(dx * dx + dy * dy)
        if in_st:
            ldot = (dx * s[2] + dy * s[3]) / l
            fs = _spring_force(p, l, ldot, dk)
            fx, fz = fs * dx / l, fs * dy / l
            mu = abs(dx) / dy if dy > 0.0 else float("inf")
        else:
            l = p.l0          # 腾空相腿不受力, 取自然长度
            fx = fz = 0.0
            mu = 0.0
        out["t"][i] = t
        out["x"][i] = s[0]
        out["y"][i] = s[1]
        out["vx"][i] = s[2]
        out["vy"][i] = s[3]
        out["l"][i] = l
        out["Fx"][i] = fx
        out["Fz"][i] = fz
        out["friction_ratio"][i] = mu
        out["E"][i] = _energy(p, s, xf, yg, dk, in_st)
    return out


# ======================================================================
# 6. Integrator #2: scipy solve_ivp / DOP853 with root-finding events
# ======================================================================
def _ev(func, terminal=True, direction=0.0):
    func.terminal = terminal
    func.direction = direction
    return func


def simulate_step_scipy(
    y_apex: float,
    vx: float,
    alpha: float,
    params: SLIPParams,
    dk: float = 0.0,
    dy_ground: float = 0.0,
    record_traj: bool = True,
    rtol: float = 1e-12,
    atol: float = 1e-14,
    n_grid: int = 2001,
) -> dict:
    """apex -> apex 单步仿真 (``solve_ivp``, DOP853, 事件根定位)。

    与 :func:`simulate_step_rk4` 返回完全相同的键, 用于独立交叉验证。
    """
    p = params
    yg = float(dy_ground)
    ca, sa = math.cos(alpha), math.sin(alpha)
    y_td_target = yg + p.l0 * ca

    if not (0.0 < alpha < 0.5 * math.pi):
        return _failed("alpha out of range (0, pi/2)")
    if y_apex <= y_td_target + 1e-12:
        return _failed("apex below touchdown height (no flight phase)")

    opts = dict(method="DOP853", rtol=rtol, atol=atol, dense_output=True)

    # ---------------- phase 1: flight ----------------
    def f_fl(t, s):
        return [s[2], s[3], 0.0, -p.g, 0.0]

    s0 = [0.0, float(y_apex), float(vx), 0.0, 0.0]
    t1_max = 2.0 * math.sqrt(2.0 * max(y_apex - yg, p.l0) / p.g) + 1.0
    sol1 = solve_ivp(
        f_fl, (0.0, t1_max), s0,
        events=[_ev(lambda t, s: s[1] - y_td_target, True, -1.0)], **opts)
    if not sol1.t_events[0].size:
        return _failed("flight1 no touchdown event")
    t1 = float(sol1.t_events[0][0])
    s_td = tuple(float(v) for v in sol1.y_events[0][0])
    if s_td[3] >= 0.0:
        return _failed("touchdown with vy >= 0")
    res_td = abs(s_td[1] - y_td_target)

    # ---------------- phase 2: stance ----------------
    xf = s_td[0] + p.l0 * sa

    def make_f_st(keff: float):
        def f_st(t, s):
            dx = s[0] - xf
            dy = s[1] - yg
            l = math.sqrt(dx * dx + dy * dy)
            comp = p.l0 - l
            a = (keff * comp) / (p.m * l) if comp > 0.0 else 0.0
            return [s[2], s[3], a * dx, a * dy - p.g, dy]
        return f_st

    def _l_ts(t, s):
        dx = s[0] - xf; dy = s[1] - yg
        return math.sqrt(dx * dx + dy * dy)

    def _ldot_ts(t, s):
        dx = s[0] - xf; dy = s[1] - yg
        return (dx * s[2] + dy * s[3]) / math.sqrt(dx * dx + dy * dy)

    t_max_st = 4.0 * math.pi / p.omega0 + 1.0
    ev_crash = _ev(lambda t, s: (s[1] - yg) - 1e-3, True, -1.0)
    ev_low = _ev(lambda t, s: s[3], False, +1.0)       # 最低点 vy = 0

    # -- segment A: touchdown -> max compression (ldot = 0), 刚度 k --
    # 与 RK4 一样在刚度切换处精确分段, 保证 dk != 0 时向量场在每段内光滑。
    s_st0 = [s_td[0], s_td[1], s_td[2], s_td[3], 0.0]
    sol2a = solve_ivp(make_f_st(p.k), (0.0, t_max_st), s_st0,
                      events=[_ev(_ldot_ts, True, +1.0), ev_crash, ev_low],
                      **opts)
    if sol2a.t_events[1].size:
        return _failed("stance: CoM hit the ground")
    if not sol2a.t_events[0].size:
        return _failed("stance no max-compression event")
    t_mc = float(sol2a.t_events[0][0])
    s_mc = [float(v) for v in sol2a.y_events[0][0]]
    l_min_exact = _l_ts(t_mc, s_mc)

    # -- segment B: max compression -> liftoff (l = l0), 刚度 k + dk --
    ev_lo = _ev(lambda t, s: _l_ts(t, s) - p.l0, True, +1.0)
    sol2b = solve_ivp(make_f_st(p.k + dk), (0.0, t_max_st), s_mc,
                      events=[ev_lo, ev_crash, ev_low], **opts)
    if sol2b.t_events[1].size:
        return _failed("stance: CoM hit the ground")
    if not sol2b.t_events[0].size:
        return _failed("stance no liftoff event")
    t_st = t_mc + float(sol2b.t_events[0][0])
    s_lo = tuple(float(v) for v in sol2b.y_events[0][0])
    if _ldot_ts(t_st, s_lo) <= 0.0:
        return _failed("liftoff with ldot <= 0")
    if s_lo[3] <= 0.0:
        return _failed("liftoff with vy <= 0 (no subsequent apex)")
    res_lo = abs(_l_ts(t_st, s_lo) - p.l0)
    z0_mean = s_lo[4] / t_st

    y_min_exact = None
    for sol_x in (sol2a, sol2b):
        if sol_x.t_events[2].size:
            y_min_exact = float(sol_x.y_events[2][0][1]) - yg
            break

    # 均匀细网格上的力 / 摩擦诊断 (与 RK4 的 dt 网格无关)
    st_s: List[tuple] = []
    st_t: List[float] = []
    for sol_x, t_a, t_b, kf in ((sol2a, 0.0, t_mc, p.k),
                                (sol2b, t_mc, t_st, p.k + dk)):
        n = max(int(round(n_grid * (t_b - t_a) / t_st)), 16)
        loc = np.linspace(0.0, t_b - t_a, n)
        vals = sol_x.sol(loc)
        st_t.extend((t_a + loc).tolist())
        st_s.extend(tuple(float(v) for v in vals[:, i]) for i in range(n))
    sm = _stance_samples_metrics(p, xf, yg, dk, st_t, st_s)

    # ---------------- phase 3: flight ----------------
    sol3 = solve_ivp(f_fl, (0.0, 2.0 * s_lo[3] / p.g + 1.0), list(s_lo),
                     events=[_ev(lambda t, s: s[3], True, -1.0)], **opts)
    if not sol3.t_events[0].size:
        return _failed("flight2 no apex event")
    t2 = float(sol3.t_events[0][0])
    s_apex = tuple(float(v) for v in sol3.y_events[0][0])
    res_ap = abs(s_apex[3])

    traj = None
    if record_traj:
        ts: List[float] = []
        ss: List[tuple] = []
        phs: List[int] = []
        for sol, t_end, off, ph in ((sol1, t1, 0.0, 0),
                                    (sol2a, t_mc, t1, 1),
                                    (sol2b, t_st - t_mc, t1 + t_mc, 1),
                                    (sol3, t2, t1 + t_st, 2)):
            n = max(int(n_grid * t_end / max(t1 + t_st + t2, 1e-9)), 32)
            loc = np.linspace(0.0, t_end, n)
            vals = sol.sol(loc)
            for i in range(n):
                ts.append(off + float(loc[i]))
                ss.append(tuple(float(v) for v in vals[:, i]))
                phs.append(ph)
        traj = _build_traj(p, ts, ss, phs, xf, yg, dk)

    return _assemble(
        p, alpha, dk, yg, y_apex, vx, xf, t1, s_td, t_st, s_lo, t2, s_apex,
        z0_mean, sm, l_min_exact, y_min_exact, t_mc, traj,
        ev_res={"touchdown": res_td, "liftoff": res_lo, "apex": res_ap},
        method="scipy_dop853",
    )


# ======================================================================
# 7. Periodic orbit: 1D shooting on the touchdown angle
# ======================================================================
def _apex_residual(alpha: float, p: SLIPParams, y_apex: float, vx: float,
                   dt: float, use_scipy: bool = False) -> float:
    """打靶残差 F(alpha) = y_apex_next(alpha) - y_apex。"""
    sim = simulate_step_scipy if use_scipy else simulate_step_rk4
    kw = {} if use_scipy else {"dt": dt}
    r = sim(y_apex, vx, alpha, p, record_traj=False, **kw)
    if not r["ok"]:
        return float("nan")
    return r["y_apex_next"] - y_apex


def _bracket_alpha(p: SLIPParams, y_apex: float, vx: float, dt: float,
                   a_lo: float = 0.02, a_hi: float = 1.10,
                   n: int = 40) -> Optional[Tuple[float, float]]:
    """扫描 alpha 找 F(alpha) 的变号区间。

    物理上: alpha 小 => 足端几乎在质心正下方 => 支撑相净加速 => 能量流向
    水平方向 => y_apex_next < y_apex (F < 0); alpha 大 => 强制动 => F > 0。
    """
    grid = np.linspace(a_lo, a_hi, n)
    prev_a = prev_f = None
    for a in grid:
        f = _apex_residual(float(a), p, y_apex, vx, dt)
        if math.isnan(f):
            prev_a = prev_f = None
            continue
        if prev_f is not None and prev_f <= 0.0 < f:
            return prev_a, float(a)
        prev_a, prev_f = float(a), f
    return None


def find_periodic_orbit(
    params: SLIPParams,
    dt: float = 2e-4,
    xtol: float = 1e-14,
    cross_check: bool = True,
) -> dict:
    """固定 ``(y_apex_star, vx_star)``, 用 ``brentq`` 1D 打靶求对称周期轨道。

    周期条件只需要一个标量方程: ``y_apex_next = y_apex_star``。
    因为 dk = 0 时能量严格守恒, 同样的最高点高度自动给出同样的水平速度,
    所以 ``vx_next = vx_star`` 是副产品 (本函数把它作为独立检验)。

    进一步地, 由能量守恒可证该条件等价于 ``vx_lo = vx_td`` (支撑相净水平
    冲量为零), 也就等价于支撑相轨迹关于最大压缩时刻的 x 反射对称,
    即 ``theta_lo = -alpha_star`` —— 这同样作为独立检验返回。
    """
    p = params
    y_a, v_a = p.y_apex_star, p.vx_star

    br = _bracket_alpha(p, y_a, v_a, dt)
    if br is None:
        return {"ok": False, "fail_reason": "no sign change of F(alpha) found",
                "alpha_star": float("nan")}

    alpha_star, res = brentq(
        _apex_residual, br[0], br[1], args=(p, y_a, v_a, dt),
        xtol=xtol, rtol=8.9e-16, maxiter=200, full_output=True)
    alpha_star = float(alpha_star)

    r_rk4 = simulate_step_rk4(y_a, v_a, alpha_star, p, dt=dt, record_traj=False)
    if not r_rk4["ok"]:
        return {"ok": False, "fail_reason": r_rk4["fail_reason"],
                "alpha_star": alpha_star}

    out = {
        "ok": True,
        "fail_reason": None,
        "alpha_star": alpha_star,
        "alpha_star_deg": math.degrees(alpha_star),
        "brentq_iterations": res.iterations,
        "brentq_function_calls": res.function_calls,
        "bracket": br,
        # ---- 周期性残差 ----
        "res_y_apex": r_rk4["y_apex_next"] - y_a,
        "res_vx": r_rk4["vx_next"] - v_a,
        # ---- 对称性检验 (独立于打靶方程) ----
        "sym_theta_lo_plus_alpha": r_rk4["theta_lo"] + alpha_star,
        "sym_vx_lo_minus_vx_td": r_rk4["vx_lo"] - r_rk4["vx_td"],
        "sym_vy_lo_plus_vy_td": r_rk4["vy_lo"] + r_rk4["vy_td"],
        "sym_T_flight": r_rk4["T_flight2"] - r_rk4["T_flight1"],
        # ---- 物理合理性指标 ----
        "step_length": r_rk4["vx_next"] * r_rk4["T_step"],
        "stride_frequency": 1.0 / r_rk4["T_step"],
        "k_rel": p.k_rel,
        "froude": p.froude,
        "l_static": p.l_static,
        "rk4": r_rk4,
    }
    for key in ("T_flight1", "T_stance", "T_flight2", "T_step", "duty_factor",
                "theta_lo", "y_min", "l_min", "max_compression_ratio",
                "Fz_max", "Fz_min", "Fz_max_bw", "max_friction_ratio",
                "td_friction_ratio", "lo_friction_ratio", "z0_mean",
                "rel_energy_err", "E_init", "vx_td", "vy_td", "vx_lo", "vy_lo"):
        out[key] = r_rk4[key]

    # ---- 物理合理性布尔判据 ----
    out["physical"] = {
        "leg_never_pulls (Fz_min >= 0)": r_rk4["Fz_min"] >= -1e-9,
        "com_above_ground (y_min > 0)": r_rk4["y_min"] > 0.0,
        "leg_not_collapsed (l_min > 0.5*l0)": r_rk4["l_min"] > 0.5 * p.l0,
        "compression < 30%": r_rk4["max_compression_ratio"] < 0.30,
        "friction feasible (mu_req < 0.8)": r_rk4["max_friction_ratio"] < 0.8,
        "has_flight_phase (duty < 1)": r_rk4["duty_factor"] < 1.0,
        "forward_running (vx_next > 0)": r_rk4["vx_next"] > 0.0,
        "energy_conserved (|err| < 1e-10)": abs(r_rk4["rel_energy_err"]) < 1e-10,
    }
    out["physical_all_ok"] = all(out["physical"].values())

    # ---- RK4 vs SciPy 对比残差 ----
    if cross_check:
        r_sp = simulate_step_scipy(y_a, v_a, alpha_star, p, record_traj=False)
        out["scipy"] = r_sp
        if r_sp["ok"]:
            keys_tight = ("y_apex_next", "vx_next", "theta_lo", "T_flight1",
                          "T_stance", "T_flight2", "T_step", "l_min", "y_min",
                          "z0_mean", "vx_lo", "vy_lo")
            keys_loose = ("Fz_max", "max_friction_ratio")
            out["cross_check"] = {kk: r_rk4[kk] - r_sp[kk]
                                  for kk in keys_tight + keys_loose}
            out["cross_check_max_tight"] = max(
                abs(r_rk4[kk] - r_sp[kk]) for kk in keys_tight)
            out["cross_check_max_loose"] = max(
                abs(r_rk4[kk] - r_sp[kk]) for kk in keys_loose)
            # 用 SciPy 独立重做打靶
            a_sp = brentq(_apex_residual, br[0], br[1],
                          args=(p, y_a, v_a, dt, True),
                          xtol=1e-13, rtol=8.9e-16, maxiter=200)
            out["alpha_star_scipy"] = float(a_sp)
            out["alpha_star_diff"] = alpha_star - float(a_sp)
        else:
            out["cross_check"] = None
            out["cross_check_max_tight"] = float("nan")
            out["cross_check_max_loose"] = float("nan")
    return out


# ======================================================================
# 8. Stance variational integration (Phi, and d/d(dk) sensitivity)
# ======================================================================
def _stance_jacobian(p: SLIPParams, xi: np.ndarray, keff: float) -> np.ndarray:
    """支撑相向量场的 4x4 Jacobian A_f(xi)。"""
    dx, dy = xi[0], xi[1]
    l = math.sqrt(dx * dx + dy * dy)
    km = keff / p.m
    a = km * (p.l0 / l - 1.0)
    c = km * p.l0 / (l * l * l)
    A = np.zeros((4, 4))
    A[0, 2] = 1.0
    A[1, 3] = 1.0
    A[2, 0] = a - c * dx * dx
    A[2, 1] = -c * dx * dy
    A[3, 0] = -c * dx * dy
    A[3, 1] = a - c * dy * dy
    return A


def _stance_f(p: SLIPParams, xi: np.ndarray, keff: float) -> np.ndarray:
    dx, dy = xi[0], xi[1]
    l = math.sqrt(dx * dx + dy * dy)
    comp = p.l0 - l
    a = (keff * comp) / (p.m * l) if comp > 0.0 else 0.0
    return np.array([xi[2], xi[3], a * dx, a * dy - p.g])


def _df_ddk(p: SLIPParams, xi: np.ndarray) -> np.ndarray:
    """向量场对蹬伸附加刚度 dk 的显式偏导 (仅蹬伸段非零), 单位 1/(N/m)。"""
    dx, dy = xi[0], xi[1]
    l = math.sqrt(dx * dx + dy * dy)
    comp = p.l0 - l
    if comp <= 0.0:
        return np.zeros(4)
    b = comp / (p.m * l)
    return np.array([0.0, 0.0, b * dx, b * dy])


def _stance_variational(p: SLIPParams, xi_td: np.ndarray, dt: float = 2e-4,
                        with_dk: bool = True) -> dict:
    """沿支撑相同时积分 状态 / 状态转移矩阵 Phi / dk 灵敏度 w。

    增广系统 (24 维): z = [xi (4), vec(Phi) (16), w (4)]

        xi'  = f(xi)
        Phi' = A_f(xi) Phi,                Phi(0) = I4
        w'   = A_f(xi) w + df/d(dk)|_ext,  w(0)  = 0

    为了让 ``df/d(dk)`` 这个 *不连续* 的被积函数不污染四阶精度, 积分被
    在最大压缩时刻 (ldot = 0) 精确切成两段, 每段内强制刚度分支。
    标称 dk = 0 时向量场在该时刻连续 (力 = k_eff (l0 - l) 连续),
    故该处不需要 saltation 修正。
    """
    nz = 24

    def pack(xi, Phi, w):
        return tuple(np.concatenate([xi, Phi.reshape(16), w]).tolist())

    def unpack(z):
        arr = np.asarray(z)
        return arr[:4], arr[4:20].reshape(4, 4), arr[20:24]

    def make_deriv(keff: float, dk_active: bool):
        def deriv(z: tuple) -> tuple:
            xi, Phi, w = unpack(z)
            A = _stance_jacobian(p, xi, keff)
            dxi = _stance_f(p, xi, keff)
            dPhi = A @ Phi
            dw = A @ w + (_df_ddk(p, xi) if dk_active else 0.0)
            return tuple(np.concatenate([dxi, dPhi.reshape(16), dw]).tolist())
        return deriv

    z0 = pack(np.asarray(xi_td, dtype=float), np.eye(4), np.zeros(4))

    def _l_z(z):
        return math.hypot(z[0], z[1])

    def _ldot_z(z):
        return (z[0] * z[2] + z[1] * z[3]) / math.hypot(z[0], z[1])

    # ---- segment 1: touchdown -> max compression (ldot = 0), 压缩分支 k ----
    d1 = make_deriv(p.k, dk_active=False)
    r1 = _flow_rk4(d1, z0, dt, t_max=2.0 * math.pi / p.omega0 + 1.0,
                   event=_ldot_z,
                   guard=lambda z: z[1] <= 1e-3)
    if r1["status"] != "event":
        return {"ok": False, "fail_reason": f"stance seg1 {r1['status']}"}
    t_mc, z_mc = r1["t"], r1["s"]

    # ---- segment 2: max compression -> liftoff (l = l0), 蹬伸分支 k + dk ----
    d2 = make_deriv(p.k, dk_active=with_dk)
    r2 = _flow_rk4(d2, z_mc, dt, t_max=2.0 * math.pi / p.omega0 + 1.0,
                   event=lambda z: _l_z(z) - p.l0,
                   guard=lambda z: z[1] <= 1e-3)
    if r2["status"] != "event":
        return {"ok": False, "fail_reason": f"stance seg2 {r2['status']}"}

    xi_lo, Phi, w = unpack(r2["s"])
    return {
        "ok": True,
        "fail_reason": None,
        "t_mc": t_mc,
        "t_lo": t_mc + r2["t"],
        "xi_mc": unpack(z_mc)[0],
        "xi_lo": xi_lo,
        "Phi": Phi,
        "w_dk": w,
        "ev_res_mc": r1["ev_res"],
        "ev_res_lo": r2["ev_res"],
    }


# ======================================================================
# 9. Exact Poincare linearization #1: analytic + variational + saltation
# ======================================================================
def _touchdown_partials(p: SLIPParams, alpha: float, y_apex: float,
                        vx: float, yg: float = 0.0):
    """解析着地偏导 (apex -> touchdown, 相对坐标 xi = [dx, dy, vx, vy])。

    返回 (xi_td, t1, S0z (4x2), S0u (4x1))。
    """
    ca, sa = math.cos(alpha), math.sin(alpha)
    h = y_apex - yg - p.l0 * ca
    if h <= 0.0:
        raise ValueError("apex below touchdown height")
    t1 = math.sqrt(2.0 * h / p.g)

    xi_td = np.array([-p.l0 * sa, p.l0 * ca, vx, -p.g * t1])

    S0z = np.zeros((4, 2))
    S0z[2, 1] = 1.0            # d vx_td / d vx
    S0z[3, 0] = -1.0 / t1      # d vy_td / d y_apex  (事件时间变分!)

    S0u = np.array([[-p.l0 * ca],
                    [-p.l0 * sa],
                    [0.0],
                    [-p.l0 * sa / t1]])
    return xi_td, t1, S0z, S0u


def linearize_poincare_saltation(
    params: SLIPParams,
    alpha_star: float,
    dt: float = 2e-4,
    y_apex: Optional[float] = None,
    vx: Optional[float] = None,
) -> dict:
    """精确 Poincare 线性化 (解析着地偏导 + 变分方程 + Saltation + 投影)。

        A_P = D E_s S0z,   B_P = D E_s S0u
        E_s = Phi - f_lo (grad_g^T Phi) / (grad_g^T f_lo)

    同时返回 **忽略离地事件修正** (E_s_no_salt = Phi) 的 ``A_P_no_salt`` /
    ``B_P_no_salt`` 用于对照。见模块 docstring 第 3 节: 对最高点截面可以
    解析证明 ``D f_lo = 0``, 因此二者恒等 —— 这是一个可验证的结论,
    而不是 "忘了加修正"。``salt_rank1_norm`` 则显示 ``E_s - Phi`` 本身
    并不为零 (秩 1), 即若截面取在离地面上, 修正必不可少。
    """
    p = params
    y_a = p.y_apex_star if y_apex is None else y_apex
    v_a = p.vx_star if vx is None else vx

    xi_td, t1, S0z, S0u = _touchdown_partials(p, alpha_star, y_a, v_a)
    var = _stance_variational(p, xi_td, dt=dt, with_dk=True)
    if not var["ok"]:
        return {"ok": False, "fail_reason": var["fail_reason"]}

    xi_lo = var["xi_lo"]
    Phi = var["Phi"]
    dx_lo, dy_lo, vx_lo, vy_lo = xi_lo
    l_lo = math.hypot(dx_lo, dy_lo)

    # 离地时 l = l0 => Fs = 0 => 向量场退化为自由落体 (与腾空相 *连续*)
    f_lo = _stance_f(p, xi_lo, p.k)
    grad_g = np.array([dx_lo / l_lo, dy_lo / l_lo, 0.0, 0.0])

    denom = float(grad_g @ f_lo)                  # = ldot_lo > 0 (横截性)
    if denom <= 0.0:
        return {"ok": False, "fail_reason": "liftoff guard not transversal"}

    # 离地事件的截面投影 (Saltation): Proj = I - f_lo grad_g^T / (grad_g^T f_lo)
    #   delta xi_event = delta xi(tau) + f_lo * delta tau,
    #   delta tau = -(grad_g^T delta xi(tau)) / (grad_g^T f_lo)
    Proj = np.eye(4) - np.outer(f_lo, grad_g) / denom
    E_s = Proj @ Phi                      # = Phi - f_lo (grad_g^T Phi)/(grad_g^T f_lo)
    E_s_no_salt = Phi.copy()

    # 离地 -> 下一最高点: 用腾空相不变量, 与时间无关
    D = np.array([[0.0, 1.0, 0.0, vy_lo / p.g],
                  [0.0, 0.0, 1.0, 0.0]])

    A_P = D @ E_s @ S0z
    B_P = D @ E_s @ S0u
    A_P_no_salt = D @ E_s_no_salt @ S0z
    B_P_no_salt = D @ E_s_no_salt @ S0u

    # 蹬伸刚度灵敏度 (单位: 每 N/m)。注意这里只用 *投影* Proj, 不能再乘 Phi
    # —— w_dk 本身已经是非齐次变分方程积出来的 d xi_lo / d(dk)。
    B_dk = (D @ Proj @ var["w_dk"]).reshape(2, 1)

    evals, evecs = np.linalg.eig(A_P)
    evals = np.real_if_close(evals, tol=1e6)
    order = np.argsort(np.abs(np.abs(evals) - 1.0))   # 最接近 1 的排前面
    evals_sorted = evals[order]

    out = {
        "ok": True,
        "fail_reason": None,
        "alpha_star": alpha_star,
        "A_P": A_P, "B_P": B_P,
        "A_P_no_salt": A_P_no_salt, "B_P_no_salt": B_P_no_salt,
        "dA_salt": A_P - A_P_no_salt,
        "dB_salt": B_P - B_P_no_salt,
        "dA_salt_norm": float(np.linalg.norm(A_P - A_P_no_salt)),
        "dB_salt_norm": float(np.linalg.norm(B_P - B_P_no_salt)),
        "salt_rank1_norm": float(np.linalg.norm(E_s - Phi)),
        "D_f_lo": D @ f_lo,
        "D_f_lo_norm": float(np.linalg.norm(D @ f_lo)),
        "B_dk": B_dk,
        "l_min_var": float(np.hypot(var["xi_mc"][0], var["xi_mc"][1])),
        "S0z": S0z, "S0u": S0u, "Phi": Phi, "E_s": E_s, "Proj": Proj, "D": D,
        "f_lo": f_lo, "grad_g": grad_g, "transversality": denom,
        "xi_td": xi_td, "xi_lo": xi_lo, "t1": t1,
        "T_stance": var["t_lo"], "t_max_compression": var["t_mc"],
        "w_dk": var["w_dk"],
        "eigvals": evals_sorted,
        "eig_abs": np.abs(evals_sorted),
        "det_A_P": float(np.linalg.det(A_P)),
        "trace_A_P": float(np.trace(A_P)),
        "liftoff_residual": var["ev_res_lo"],
    }
    out.update(energy_manifold_reduction(p, A_P, B_P, vx_star=v_a))
    return out


# ======================================================================
# 10. Energy structure: left eigenvector, rank deficiency, 1D reduction
# ======================================================================
def energy_manifold_reduction(params: SLIPParams, A_P: np.ndarray,
                              B_P: np.ndarray,
                              vx_star: Optional[float] = None) -> dict:
    """能量守恒左特征向量与等能量流形上的 1D 降维线性化。

    最高点总能量 ``E = m g y_apex + 0.5 m vx^2`` 在被动 (dk = 0) 平地
    行走下逐步守恒, 故

        w_E = [m g, m vx_star]  是 A_P 的 *左* 特征向量, 特征值 1
        w_E A_P = w_E,   w_E B_P = 0   =>   rank[B_P, A_P B_P] = 1

    等能量流形的切向量 ``p_tan = [-vx/g, 1]^T`` 张成 ker(w_E), 约化为

        d vx_{k+1} = a_P d vx_k + b_P d alpha_k

    其中 ``a_P`` 必然等于 ``A_P`` 的非单位特征值。
    """
    p = params
    v = p.vx_star if vx_star is None else vx_star
    w_E = np.array([p.m * p.g, p.m * v])

    res_left = w_E @ A_P - w_E
    res_B = w_E @ B_P

    C = np.hstack([B_P, A_P @ B_P])              # 2x2 可控性矩阵
    rank_C = int(np.linalg.matrix_rank(C, tol=1e-9 * max(1.0, np.abs(C).max())))

    # --- 1D reduction on the constant-energy manifold ---
    p_tan = np.array([-v / p.g, 1.0])            # w_E @ p_tan = 0
    img = A_P @ p_tan
    a_P = float(img[1] / p_tan[1])               # p_tan[1] = 1
    a_P_colinearity = float(np.linalg.norm(img - a_P * p_tan))
    b_P = float(B_P[1, 0])

    evals = np.linalg.eigvals(A_P)
    idx_unit = int(np.argmin(np.abs(evals - 1.0)))
    idx_other = 1 - idx_unit
    lam_unit = complex(evals[idx_unit])
    lam_other = complex(evals[idx_other])

    return {
        "w_E": w_E,
        "w_E_residual": res_left,
        "w_E_residual_norm": float(np.linalg.norm(res_left)),
        "w_E_B_P": float(res_B[0]),
        "ctrb_matrix_2d": C,
        "ctrb_rank_2d": rank_C,
        "ctrb_svals_2d": np.linalg.svd(C, compute_uv=False),
        "p_tan": p_tan,
        "a_P": a_P,
        "b_P": b_P,
        "a_P_colinearity_res": a_P_colinearity,
        "eig_unit": lam_unit,
        "eig_nonunit": lam_other,
        "eig_unit_err": abs(lam_unit - 1.0),
        "a_P_vs_eig": abs(a_P - lam_other.real),
        "stable_1d": abs(a_P) < 1.0,
        "a_P_from_trace": float(np.trace(A_P) - 1.0),
        "deadbeat_gain_1d": (a_P / b_P) if b_P != 0.0 else float("inf"),
    }


# ======================================================================
# 11. Exact Poincare linearization #2: central finite differences
# ======================================================================
def linearize_poincare_fd(
    params: SLIPParams,
    alpha_star: float,
    eps: float = 1e-6,
    dt: float = 5e-5,
    y_apex: Optional[float] = None,
    vx: Optional[float] = None,
    dk_eps: float = 1.0,
) -> dict:
    """中心有限差分求 ``A_P_fd`` (2x2), ``B_P_fd`` (2x1), 以及 dk 列。

    用 :func:`simulate_step_rk4` 的全非线性混合仿真做差分, 完全不依赖
    解析推导, 因此是对 :func:`linearize_poincare_saltation` 的独立验证。

    Notes
    -----
    * 腾空相 RK4 精确 + 事件二分到 ~1e-16, 所以差分噪声主要来自支撑相的
      截断误差对初值的 *导数*, 而非绝对误差, 实测残差 ~1e-9。
    * ``dk_eps`` 单位 N/m; 在 dk = 0 处映射对 dk 是光滑的 (蹬伸段被积函数
      与 dk 符号无关), 故中心差分合法。
    """
    p = params
    y_a = p.y_apex_star if y_apex is None else y_apex
    v_a = p.vx_star if vx is None else vx

    def P(z0: float, z1: float, u: float, dk: float = 0.0):
        r = simulate_step_rk4(z0, z1, u, p, dk=dk, dt=dt, record_traj=False)
        if not r["ok"]:
            raise RuntimeError(f"FD sample failed: {r['fail_reason']}")
        return np.array([r["y_apex_next"], r["vx_next"]])

    # --- A_P_fd ---
    A_fd = np.zeros((2, 2))
    for j, base in enumerate((y_a, v_a)):
        h = eps * max(1.0, abs(base))
        if j == 0:
            col = (P(y_a + h, v_a, alpha_star) - P(y_a - h, v_a, alpha_star))
        else:
            col = (P(y_a, v_a + h, alpha_star) - P(y_a, v_a - h, alpha_star))
        A_fd[:, j] = col / (2.0 * h)

    # --- B_P_fd ---
    h_u = eps
    B_fd = ((P(y_a, v_a, alpha_star + h_u) - P(y_a, v_a, alpha_star - h_u))
            / (2.0 * h_u)).reshape(2, 1)

    # --- dk column ---
    B_dk_fd = ((P(y_a, v_a, alpha_star, +dk_eps)
                - P(y_a, v_a, alpha_star, -dk_eps))
               / (2.0 * dk_eps)).reshape(2, 1)

    return {
        "ok": True,
        "A_P_fd": A_fd,
        "B_P_fd": B_fd,
        "B_dk_fd": B_dk_fd,
        "eps": eps,
        "dt": dt,
        "dk_eps": dk_eps,
        "eigvals_fd": np.linalg.eigvals(A_fd),
    }


# ======================================================================
# 12. Fully-actuated 2-input model: u = [d_alpha, d_k]
# ======================================================================
def linearize_actuated_slip(
    params: SLIPParams,
    alpha_star: float,
    dt: float = 2e-4,
    dk_unit: str = "kN/m",
    lin: Optional[dict] = None,
) -> dict:
    """带蹬伸刚度调节的 2 输入模型, 得到 2D *全可控* 的 ``(A_act, B_act)``。

    状态 ``z = [d y_apex, d vx]``, 输入

        u = [d_alpha, d_k]

    其中 ``d_alpha`` 单位 rad, ``d_k`` 是 *蹬伸段* 的附加刚度。

    单位约定 (``dk_unit``)
    --------------------
    * ``"N/m"``  : B 的第二列是 d z / d(dk) [per (N/m)] —— 原生 SI, 但数值
      很小 (~1e-5), 直接拿去做 LQR 会病态。
    * ``"kN/m"`` (默认) : 第二列乘 1000, 即 d z / d(dk) [per (kN/m)]。
      推荐用这个做数值优化, 两列幅值相当。

    被动 SLIP 的 ``B_P`` 被能量守恒左特征向量零化 (``w_E B_P = 0``), 所以
    单靠落脚点只有 1 个可控方向; 加入 ``d_k`` 这个 *做功* 输入后
    ``w_E B_dk = 0.5 (l0 - l_min)^2 > 0``, 两个输入张成整个 2D 切空间。
    """
    p = params
    L = lin if lin is not None else linearize_poincare_saltation(
        p, alpha_star, dt=dt)
    if not L["ok"]:
        return {"ok": False, "fail_reason": L["fail_reason"]}

    scale = 1000.0 if dk_unit == "kN/m" else 1.0
    if dk_unit not in ("kN/m", "N/m"):
        raise ValueError("dk_unit must be 'kN/m' or 'N/m'")

    A_act = L["A_P"].copy()
    B_act = np.hstack([L["B_P"], L["B_dk"] * scale])

    C = np.hstack([B_act, A_act @ B_act])              # 2x4
    svals = np.linalg.svd(C, compute_uv=False)
    rank_C = int(np.linalg.matrix_rank(C, tol=1e-9 * max(1.0, svals[0])))
    rank_B = int(np.linalg.matrix_rank(B_act,
                                       tol=1e-9 * max(1.0, np.abs(B_act).max())))

    # 可控性 Gramian (有限步, n = 2): W = sum_{i=0}^{1} A^i B B^T (A^i)^T
    W = B_act @ B_act.T + A_act @ B_act @ B_act.T @ A_act.T
    W = 0.5 * (W + W.T)
    w_eig = np.linalg.eigvalsh(W)

    # 能量方向的输入增益: w_E B = [0, 0.5 (l0 - l_min)^2 * scale]
    w_E = L["w_E"]
    wEB = w_E @ B_act

    return {
        "ok": True,
        "fail_reason": None,
        "dk_unit": dk_unit,
        "u_labels": ("d_alpha [rad]", f"d_k [{dk_unit}]"),
        "A_act": A_act,
        "B_act": B_act,
        "B_act_SI": np.hstack([L["B_P"], L["B_dk"]]),
        "ctrb_matrix": C,
        "ctrb_rank": rank_C,
        "ctrb_svals": svals,
        "rank_B": rank_B,
        "gramian": W,
        "gramian_eigvals": w_eig,
        "gramian_min_eig": float(w_eig.min()),
        "gramian_cond": float(w_eig.max() / w_eig.min()) if w_eig.min() > 0
        else float("inf"),
        "gramian_pos_def": bool(w_eig.min() > 0.0),
        "fully_controllable": rank_C == 2 and bool(w_eig.min() > 0.0),
        "w_E_B_act": wEB,
        "w_E_B_dk_theory": 0.5 * (p.l0 - L["l_min_var"]) ** 2 * scale,
        "eigvals_open_loop": L["eigvals"],
    }


# ======================================================================
# 13. Passive stability scan over (k, vx_star)
# ======================================================================
def scan_passive_stability(
    params: SLIPParams,
    k_vals: Sequence[float],
    vx_vals: Sequence[float],
    dt: float = 4e-4,
    verbose: bool = False,
) -> dict:
    """扫描 ``(k, vx_star)`` 平面上的周期轨道着地角与等能量流形特征值。

    对每个格点重新求一次周期轨道 ``alpha_star(k, vx)``, 再做一次精确
    线性化, 记录 1D 约化特征值 ``a_P`` 及其模 ``|a_P|``。
    ``|a_P| < 1`` 的格点表示 *被动* (固定落脚角) 就已经渐近稳定。

    Returns
    -------
    dict : 键 ``alpha_star`` / ``a_P`` / ``abs_a_P`` / ``b_P`` /
           ``max_friction_ratio`` / ``max_compression_ratio`` / ``Fz_max_bw``
           / ``duty_factor`` / ``ok`` 均为形状 ``(len(k_vals), len(vx_vals))``
           的数组, 失败格点填 NaN。
    """
    nk, nv = len(k_vals), len(vx_vals)
    keys = ("alpha_star", "a_P", "abs_a_P", "b_P", "max_friction_ratio",
            "max_compression_ratio", "Fz_max_bw", "duty_factor", "T_step")
    out = {kk: np.full((nk, nv), np.nan) for kk in keys}
    out["ok"] = np.zeros((nk, nv), dtype=bool)

    for i, kv in enumerate(k_vals):
        for j, vv in enumerate(vx_vals):
            p = replace(params, k=float(kv), vx_star=float(vv))
            try:
                po = find_periodic_orbit(p, dt=dt, cross_check=False)
            except (ValueError, RuntimeError):
                continue
            if not po.get("ok"):
                continue
            a_star = po["alpha_star"]
            try:
                L = linearize_poincare_saltation(p, a_star, dt=dt)
            except (ValueError, RuntimeError):
                continue
            if not L["ok"]:
                continue
            out["ok"][i, j] = True
            out["alpha_star"][i, j] = a_star
            out["a_P"][i, j] = L["a_P"]
            out["abs_a_P"][i, j] = abs(L["a_P"])
            out["b_P"][i, j] = L["b_P"]
            for kk in ("max_friction_ratio", "max_compression_ratio",
                       "Fz_max_bw", "duty_factor", "T_step"):
                out[kk][i, j] = po[kk]
            if verbose:
                print(f"    k={kv:7.0f}  vx={vv:4.2f}  "
                      f"alpha*={math.degrees(a_star):6.3f} deg  "
                      f"a_P={L['a_P']:+.6f}")
    out["k_vals"] = np.asarray(k_vals, dtype=float)
    out["vx_vals"] = np.asarray(vx_vals, dtype=float)
    out["n_stable"] = int(np.nansum(out["abs_a_P"] < 1.0))
    return out


# ======================================================================
# 14. Self-check
# ======================================================================
class _Checker:
    """小型断言收集器。"""

    def __init__(self) -> None:
        self.n_pass = 0
        self.n_fail = 0
        self.failures: List[str] = []

    def __call__(self, name: str, cond: bool, detail: str = "") -> bool:
        cond = bool(cond)
        if cond:
            self.n_pass += 1
            print(f"    [ OK ] {name}" + (f"   ({detail})" if detail else ""))
        else:
            self.n_fail += 1
            self.failures.append(name)
            print(f"    [FAIL] {name}" + (f"   ({detail})" if detail else ""))
        return cond

    def near(self, name: str, value: float, tol: float, ref: float = 0.0,
             fmt: str = ".3e") -> bool:
        err = abs(value - ref)
        return self(name, err <= tol, f"|err| = {err:{fmt}} <= {tol:{fmt}}")


def _hdr(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def _mat(name: str, A: np.ndarray, indent: str = "      ") -> None:
    txt = np.array2string(np.asarray(A), precision=10, suppress_small=False,
                          max_line_width=140,
                          formatter={"float_kind": lambda v: f"{v: .10e}"})
    print(f"{indent}{name} =")
    for line in txt.splitlines():
        print(f"{indent}  {line}")


def _self_check() -> int:
    ck = _Checker()
    p = SLIPParams()

    # ---------------------------------------------------------------- 0
    _hdr("0. 模型参数 SLIPParams")
    print(f"    m = {p.m} kg,  g = {p.g} m/s^2,  l0 = {p.l0} m,  k = {p.k} N/m")
    print(f"    y_apex* = {p.y_apex_star} m,  vx* = {p.vx_star} m/s")
    print(f"    omega0 = sqrt(k/m) = {p.omega0:.6f} rad/s"
          f"   (T_spring = {2*math.pi/p.omega0:.6f} s)")
    print(f"    静态腿长 l_static = l0 - m g / k = {p.l_static:.6f} m"
          f"   (静态压缩 {p.m*p.g/p.k*1e3:.3f} mm)")
    print(f"    相对刚度 k l0/(m g) = {p.k_rel:.4f},  Froude = {p.froude:.4f}")
    ck("apex 高于着地所需最低高度", p.y_apex_star > p.l0,
       f"y_apex* = {p.y_apex_star} > l0 = {p.l0}")

    # ---------------------------------------------------------------- 1
    _hdr("1. 两种积分器的一步仿真对照 (RK4 vs SciPy DOP853)")
    a_probe = 0.30
    r_rk = simulate_step_rk4(p.y_apex_star, p.vx_star, a_probe, p)
    r_sp = simulate_step_scipy(p.y_apex_star, p.vx_star, a_probe, p)
    ck("RK4 单步成功", r_rk["ok"], str(r_rk["fail_reason"]))
    ck("SciPy 单步成功", r_sp["ok"], str(r_sp["fail_reason"]))
    print(f"    alpha = {a_probe} rad ({math.degrees(a_probe):.3f} deg)")
    tight_keys = ("y_apex_next", "vx_next", "theta_lo", "T_flight1",
                  "T_stance", "T_flight2", "T_step", "y_min", "l_min",
                  "z0_mean", "max_compression_ratio", "max_friction_ratio")
    loose_keys = ("Fz_max",)   # 由采样网格上的 max 得到 (两边网格不同)
    print(f"    {'quantity':<24}{'RK4':>22}{'SciPy DOP853':>22}{'diff':>13}"
          f"  {'kind':<6}")
    worst_t = worst_l = 0.0
    for kk in tight_keys + loose_keys:
        d = r_rk[kk] - r_sp[kk]
        tight = kk in tight_keys
        if tight:
            worst_t = max(worst_t, abs(d))
        else:
            worst_l = max(worst_l, abs(d) / max(abs(r_rk[kk]), 1e-30))
        print(f"    {kk:<24}{r_rk[kk]:>22.14f}{r_sp[kk]:>22.14f}{d:>13.2e}"
              f"  {'event' if tight else 'grid':<6}")
    ck("两积分器的事件类指标一致 (绝对 < 1e-8)", worst_t < 1e-8,
       f"max diff = {worst_t:.3e}")
    ck("两积分器的网格类指标一致 (相对 < 1e-5)", worst_l < 1e-5,
       f"max rel diff = {worst_l:.3e};  Fz_max 是在采样点上取 max, "
       f"RK4 用 dt = 2e-4 网格而 SciPy 用 2001 点均匀网格, "
       f"故只能到 O(dt^2) 一致")
    for nm, r in (("RK4", r_rk), ("SciPy", r_sp)):
        res = max(r["event_residuals"].values())
        ck(f"{nm} 事件定位精度 < 1e-12", res < 1e-12,
           "residuals: " + ", ".join(f"{a}={b:.2e}"
                                     for a, b in r["event_residuals"].items()))
    for nm, r in (("RK4", r_rk), ("SciPy", r_sp)):
        ck(f"{nm} 能量守恒 (dk = 0)", abs(r["rel_energy_err"]) < 1e-12,
           f"rel_energy_err = {r['rel_energy_err']:.3e}")
    tr = r_rk["traj"]
    ck("traj 字段齐全",
       all(key in tr for key in ("t", "x", "y", "vx", "vy", "l", "Fx", "Fz",
                                "friction_ratio", "E", "phase")),
       f"n_samples = {len(tr['t'])}, phases = {sorted(set(tr['phase'].tolist()))}")
    dE = np.max(np.abs(tr["E"] - r_rk["E_init"])) / r_rk["E_init"]
    ck("整条轨迹逐点能量守恒", dE < 1e-12, f"max |dE/E| = {dE:.3e}")
    ck("支撑相 Fz >= 0 (单边弹簧, 腿不拉地)", r_rk["Fz_min"] >= -1e-9,
       f"Fz_min = {r_rk['Fz_min']:.3e} N, Fz_max = {r_rk['Fz_max']:.3f} N")
    mu_geo = np.max(np.abs(tr["Fx"][tr["phase"] == 1])
                    / np.maximum(tr["Fz"][tr["phase"] == 1], 1e-30))
    ck("|Fx/Fz| = |dx/dy| = |tan(theta)| (力沿腿轴)",
       abs(mu_geo - r_rk["max_friction_ratio"]) < 1e-9,
       f"|Fx/Fz|max = {mu_geo:.12f} vs |dx/dy|max = {r_rk['max_friction_ratio']:.12f}")

    # ---------------------------------------------------------------- 2
    _hdr("2. 周期轨道打靶 find_periodic_orbit (brentq)")
    po = find_periodic_orbit(p)
    ck("找到周期轨道", po["ok"], str(po.get("fail_reason")))
    a_star = po["alpha_star"]
    print(f"    bracket = [{po['bracket'][0]:.4f}, {po['bracket'][1]:.4f}] rad,"
          f"  brentq iters = {po['brentq_iterations']}")
    print(f"    alpha*  = {a_star:.15f} rad = {po['alpha_star_deg']:.9f} deg")
    print(f"    alpha*(SciPy 独立打靶) = {po['alpha_star_scipy']:.15f} rad")
    ck.near("周期条件 y_apex_next = y_apex*", po["res_y_apex"], 1e-12)
    ck.near("副产品 vx_next = vx* (能量守恒推论)", po["res_vx"], 1e-11)
    ck.near("对称性 theta_lo = -alpha*", po["sym_theta_lo_plus_alpha"], 1e-11)
    ck.near("对称性 vx_lo = vx_td (净水平冲量 = 0)",
            po["sym_vx_lo_minus_vx_td"], 1e-11)
    ck.near("对称性 vy_lo = -vy_td", po["sym_vy_lo_plus_vy_td"], 1e-11)
    ck.near("对称性 T_flight1 = T_flight2", po["sym_T_flight"], 1e-11)
    ck.near("RK4 / SciPy 两种打靶的 alpha* 一致", po["alpha_star_diff"], 1e-11)
    ck("RK4 vs SciPy 事件类指标残差 < 1e-9",
       po["cross_check_max_tight"] < 1e-9,
       f"max = {po['cross_check_max_tight']:.3e}")
    ck("RK4 vs SciPy 网格类指标残差 < 1e-6",
       po["cross_check_max_loose"] < 1e-6,
       f"max = {po['cross_check_max_loose']:.3e}")

    print("\n    --- 周期轨道物理量 ---")
    rows = [
        ("着地角 alpha*", f"{a_star:.9f} rad = {po['alpha_star_deg']:.6f} deg"),
        ("离地角 theta_lo", f"{po['theta_lo']:.9f} rad = "
                            f"{math.degrees(po['theta_lo']):.6f} deg"),
        ("腾空1 / 支撑 / 腾空2 [s]",
         f"{po['T_flight1']:.9f} / {po['T_stance']:.9f} / {po['T_flight2']:.9f}"),
        ("步周期 T_step [s] / 步频 [Hz]",
         f"{po['T_step']:.9f} / {po['stride_frequency']:.6f}"),
        ("占空比 duty = T_st/T_step", f"{po['duty_factor']:.9f}"),
        ("步长 [m]", f"{po['step_length']:.9f}"),
        ("最低质心高度 y_min [m]", f"{po['y_min']:.9f}"),
        ("最短腿长 l_min [m]", f"{po['l_min']:.9f}"),
        ("最大压缩率 (l0-l_min)/l0", f"{po['max_compression_ratio']:.9f}"),
        ("支撑相平均高度 z0_mean [m]", f"{po['z0_mean']:.9f}"),
        ("峰值垂直力 Fz_max [N] / 体重倍数",
         f"{po['Fz_max']:.6f} / {po['Fz_max_bw']:.6f}"),
        ("最小垂直力 Fz_min [N]", f"{po['Fz_min']:.3e}"),
        ("所需摩擦系数 mu_req (max)", f"{po['max_friction_ratio']:.9f}"),
        ("  着地 / 离地 处", f"{po['td_friction_ratio']:.9f} / "
                            f"{po['lo_friction_ratio']:.9f}"),
        ("着地速度 (vx, vy) [m/s]", f"({po['vx_td']:.9f}, {po['vy_td']:.9f})"),
        ("离地速度 (vx, vy) [m/s]", f"({po['vx_lo']:.9f}, {po['vy_lo']:.9f})"),
        ("相对能量误差", f"{po['rel_energy_err']:.3e}"),
        ("总机械能 E [J]", f"{po['E_init']:.9f}"),
    ]
    for nm, val in rows:
        print(f"    {nm:<32}{val}")
    ck("周期轨道全部物理合理性判据通过", po["physical_all_ok"],
       "; ".join(f"{a}={b}" for a, b in po["physical"].items() if not b)
       or "all true")
    ck("mu_req 的最大值出现在着地 / 离地端点",
       abs(po["max_friction_ratio"] - po["td_friction_ratio"]) < 1e-9,
       f"max = {po['max_friction_ratio']:.12f}, "
       f"tan(alpha*) = {po['td_friction_ratio']:.12f}")

    # ---------------------------------------------------------------- 3
    _hdr("3. 精确 Poincare 线性化 #1: 解析着地偏导 + 变分方程 + Saltation")
    L = linearize_poincare_saltation(p, a_star)
    ck("线性化成功", L["ok"], str(L.get("fail_reason")))
    print("\n    --- 链路各环节 ---")
    _mat("S0z  (d xi_td / d z,   4x2)", L["S0z"])
    _mat("S0u  (d xi_td / d alpha, 4x1)", L["S0u"])
    _mat("Phi(tau_st)  (支撑相状态转移, 4x4)", L["Phi"])
    _mat("f_lo  (离地处向量场, Fs = 0 => 自由落体)", L["f_lo"].reshape(4, 1))
    _mat("grad_g  (离地守卫 l - l0 的梯度)", L["grad_g"].reshape(4, 1))
    print(f"      横截性 grad_g^T f_lo = ldot_lo = {L['transversality']:.12f} > 0")
    _mat("E_s = Phi - f_lo (grad_g^T Phi)/(grad_g^T f_lo)", L["E_s"])
    _mat("D  (离地 -> 下一最高点投影, 2x4)", L["D"])
    print("\n    --- 结果 ---")
    _mat("A_P  (2x2)", L["A_P"])
    _mat("B_P  (2x1, d/d alpha)", L["B_P"])
    _mat("A_P_no_salt  (忽略离地事件修正: E_s := Phi)", L["A_P_no_salt"])
    _mat("B_P_no_salt", L["B_P_no_salt"])
    print(f"      ||E_s - Phi||_F          = {L['salt_rank1_norm']:.6e}"
          "   <- saltation 本身非零 (秩 1)")
    print(f"      ||D f_lo||               = {L['D_f_lo_norm']:.3e}"
          "   <- 最高点不变量沿腾空场的李导数 = 0")
    print(f"      ||A_P - A_P_no_salt||_F  = {L['dA_salt_norm']:.3e}")
    print(f"      ||B_P - B_P_no_salt||_F  = {L['dB_salt_norm']:.3e}")
    ck("Saltation 项本身非零 (若截面取在离地面则不可省略)",
       L["salt_rank1_norm"] > 1e-3, f"||E_s - Phi|| = {L['salt_rank1_norm']:.4f}")
    ck.near("D f_lo = 0 (解析可证)", L["D_f_lo_norm"], 1e-10)
    ck("=> 对最高点截面, A_P_no_salt == A_P (恒等, 非巧合)",
       L["dA_salt_norm"] < 1e-12 and L["dB_salt_norm"] < 1e-12,
       f"dA = {L['dA_salt_norm']:.2e}, dB = {L['dB_salt_norm']:.2e}")
    print("      [注] 着地侧的事件时间变分 (S0z[3,0] = -1/t1 = "
          f"{L['S0z'][3, 0]:.6f}) 绝不能漏,")
    print("           下面第 4 节的有限差分会立刻抓出漏项。")
    ck.near("Phi 的 det 满足 Liouville 定理 (支撑相向量场无散度 => det = 1)",
            float(np.linalg.det(L["Phi"])), 1e-10, 1.0)

    # ---------------------------------------------------------------- 4
    _hdr("4. 精确 Poincare 线性化 #2: 中心有限差分交叉验证")
    FD = linearize_poincare_fd(p, a_star, eps=1e-6)
    _mat("A_P_fd  (2x2)", FD["A_P_fd"])
    _mat("B_P_fd  (2x1)", FD["B_P_fd"])
    eA = float(np.linalg.norm(L["A_P"] - FD["A_P_fd"]))
    eB = float(np.linalg.norm(L["B_P"] - FD["B_P_fd"]))
    ck("||A_P - A_P_fd|| < 1e-7", eA < 1e-7, f"= {eA:.3e}")
    ck("||B_P - B_P_fd|| < 1e-6", eB < 1e-6, f"= {eB:.3e}")
    # 漏掉着地事件时间变分的后果 (演示用)
    S0z_bad = L["S0z"].copy()
    S0z_bad[3, 0] = 0.0
    A_bad = L["D"] @ L["E_s"] @ S0z_bad
    print(f"      [演示] 若漏掉 S0z[3,0] = -1/t1: "
          f"||A_bad - A_P_fd|| = {np.linalg.norm(A_bad - FD['A_P_fd']):.4f}")
    ck("漏掉着地事件时间变分会产生 O(1) 错误 (有限差分可检出)",
       np.linalg.norm(A_bad - FD["A_P_fd"]) > 0.1,
       f"A_bad[:,0] = {A_bad[:, 0]} vs A_P[:,0] = {L['A_P'][:, 0]}")

    # ---------------------------------------------------------------- 5
    _hdr("5. 能量结构: 左特征向量 / 秩亏 / 等能量流形 1D 降维")
    print(f"      w_E = [m g, m vx*] = {L['w_E']}")
    print(f"      w_E A_P - w_E = {L['w_E_residual']}")
    ck.near("w_E A_P - w_E = 0 (能量守恒左特征向量)",
            L["w_E_residual_norm"], 1e-9)
    ck.near("w_E B_P = 0 (改变落脚角不改变能量)", L["w_E_B_P"], 1e-9)
    print(f"      A_P 特征值: {L['eigvals']}")
    ck.near("A_P 有单位特征值 1", L["eig_unit_err"], 1e-9)
    print(f"      可控性矩阵 [B_P, A_P B_P] 的奇异值: {L['ctrb_svals_2d']}")
    ck("2D 可控性秩 = 1 (被动 SLIP 落脚点不可控能量方向)",
       L["ctrb_rank_2d"] == 1, f"rank = {L['ctrb_rank_2d']}")
    print(f"      等能量流形切向量 p_tan = [-vx*/g, 1] = {L['p_tan']}")
    print(f"      1D 降维线性化:  d vx_(k+1) = a_P d vx_k + b_P d alpha_k")
    print(f"          a_P = {L['a_P']:.12f}     b_P = {L['b_P']:.12f} [1/rad]")
    ck.near("A_P p_tan = a_P p_tan (流形不变)", L["a_P_colinearity_res"], 1e-10)
    ck.near("a_P = A_P 的非单位特征值", L["a_P_vs_eig"], 1e-10)
    ck.near("a_P = trace(A_P) - 1", L["a_P"], 1e-9, L["a_P_from_trace"])
    print(f"      |a_P| = {abs(L['a_P']):.9f}  =>  "
          f"{'被动自稳定' if L['stable_1d'] else '被动不稳定, 需要反馈'}")
    ck("b_P != 0 => 1D 降维系统可控 (落脚角有权限)", abs(L["b_P"]) > 1e-3,
       f"b_P = {L['b_P']:.6f}, 无差拍增益 a_P/b_P = "
       f"{L['deadbeat_gain_1d']:.9f} rad/(m/s)")
    # 闭环验证: 1D 无差拍反馈
    kdb = L["deadbeat_gain_1d"]
    dv = 0.02
    y_pert = p.y_apex_star - (p.vx_star / p.g) * dv   # 保持等能量
    r_cl = simulate_step_rk4(y_pert, p.vx_star + dv, a_star - kdb * dv, p,
                             record_traj=False)
    err_cl = abs(r_cl["vx_next"] - p.vx_star)
    print(f"      [非线性验证] dv = {dv} m/s, 施加 d alpha = -a_P/b_P * dv = "
          f"{-kdb*dv:+.6f} rad")
    print(f"                   => |vx_next - vx*| = {err_cl:.3e} m/s "
          f"(开环为 {abs(L['a_P'])*dv:.3e})")
    ck("1D 无差拍反馈把误差压到二阶小量", err_cl < 0.05 * abs(L["a_P"]) * dv,
       f"{err_cl:.3e} << {abs(L['a_P'])*dv:.3e}")

    # ---------------------------------------------------------------- 6
    _hdr("6. 双线性刚度: 能量注入与 dk 灵敏度")
    for dk in (0.0, 200.0, -200.0):
        r1 = simulate_step_rk4(p.y_apex_star, p.vx_star, a_star, p, dk=dk,
                               record_traj=False)
        r2 = simulate_step_scipy(p.y_apex_star, p.vx_star, a_star, p, dk=dk,
                                 record_traj=False)
        inj, th = r1["E_inject"], r1["E_inject_theory"]
        rel = abs(inj - th) / max(abs(th), 1e-12)
        print(f"    dk = {dk:+8.1f} N/m:  Delta_E = {inj:+.12f} J,  "
              f"0.5 dk (l0-l_min)^2 = {th:+.12f} J")
        ck(f"dk = {dk:+.0f}: 能量注入 = 0.5 dk (l0 - l_min)^2",
           rel < 1e-9 if abs(th) > 1e-12
           else abs(inj) / r1["E_init"] < 1e-12,
           f"rel err = {rel:.2e}" if abs(th) > 1e-12
           else f"|Delta_E|/E = {abs(inj)/r1['E_init']:.2e} (严格保守)")
        ck(f"dk = {dk:+.0f}: RK4 与 SciPy 一致",
           abs(r1["y_apex_next"] - r2["y_apex_next"]) < 1e-9
           and abs(r1["vx_next"] - r2["vx_next"]) < 1e-9,
           f"d y_apex = {r1['y_apex_next']-r2['y_apex_next']:.2e}, "
           f"d vx = {r1['vx_next']-r2['vx_next']:.2e}")
    eDK = float(np.linalg.norm(L["B_dk"] - FD["B_dk_fd"]))
    rDK = eDK / float(np.linalg.norm(L["B_dk"]))
    print(f"    d z / d(dk) 变分解  = {L['B_dk'].ravel()}  [per N/m]")
    print(f"    d z / d(dk) 有限差分 = {FD['B_dk_fd'].ravel()}  [per N/m]")
    ck("非齐次变分方程的 dk 灵敏度与有限差分一致 (rel < 1e-6)",
       rDK < 1e-6, f"rel err = {rDK:.3e}")

    # ---------------------------------------------------------------- 7
    _hdr("7. 带刚度调节的 2 输入全可控模型 linearize_actuated_slip")
    AC = linearize_actuated_slip(p, a_star, lin=L)
    print(f"    输入 u = ({AC['u_labels'][0]}, {AC['u_labels'][1]})")
    _mat("A_act (2x2)", AC["A_act"])
    _mat("B_act (2x2)", AC["B_act"])
    print(f"      [SI 原生单位 per (N/m) 的第二列: "
          f"{AC['B_act_SI'][:, 1]}]")
    print(f"      可控性矩阵奇异值: {AC['ctrb_svals']}")
    ck("rank(B_act) = 2", AC["rank_B"] == 2, f"rank = {AC['rank_B']}")
    ck("可控性矩阵 [B, AB] 满秩 (rank = 2)", AC["ctrb_rank"] == 2,
       f"rank = {AC['ctrb_rank']}")
    print(f"      可控性 Gramian 特征值: {AC['gramian_eigvals']}")
    ck("可控性 Gramian 正定", AC["gramian_pos_def"],
       f"lambda_min = {AC['gramian_min_eig']:.6e}, "
       f"cond = {AC['gramian_cond']:.3e}")
    ck("2 输入模型全可控", AC["fully_controllable"])
    print(f"      w_E B_act = {AC['w_E_B_act']}")
    ck.near("w_E B_act 的 d_k 分量 = 0.5 (l0 - l_min)^2 (做功方向)",
            float(AC["w_E_B_act"][1]), 1e-6, AC["w_E_B_dk_theory"])
    ck.near("w_E B_act 的 d_alpha 分量 = 0 (保守方向)",
            float(AC["w_E_B_act"][0]), 1e-9)

    # ---------------------------------------------------------------- 8
    _hdr("8. 地形扰动 dy_ground 的鲁棒性")
    for dyg in (-0.03, 0.0, 0.03):
        r1 = simulate_step_rk4(p.y_apex_star, p.vx_star, a_star, p,
                               dy_ground=dyg, record_traj=False)
        r2 = simulate_step_scipy(p.y_apex_star, p.vx_star, a_star, p,
                                 dy_ground=dyg, record_traj=False)
        print(f"    dy_ground = {dyg:+.3f} m:  y_apex_next = "
              f"{r1['y_apex_next']:.12f} m (相对新地面),  "
              f"vx_next = {r1['vx_next']:.12f} m/s")
        ck(f"dy_ground = {dyg:+.3f}: 绝对能量仍守恒",
           abs(r1["rel_energy_err"]) < 1e-12,
           f"rel_energy_err = {r1['rel_energy_err']:.2e}")
        ck(f"dy_ground = {dyg:+.3f}: RK4 与 SciPy 一致",
           abs(r1["y_apex_next"] - r2["y_apex_next"]) < 1e-9,
           f"diff = {r1['y_apex_next']-r2['y_apex_next']:.2e}")

    # ---------------------------------------------------------------- 9
    _hdr("9. 被动稳定性扫描 scan_passive_stability (k, vx*)")
    k_vals = [2000.0, 4000.0, 8000.0, 16000.0]
    vx_vals = [1.0, 2.0, 3.0, 4.5, 6.0]
    SC = scan_passive_stability(p, k_vals, vx_vals)
    hdr = "      k [N/m] \\ vx* [m/s] " + "".join(f"{v:>12.2f}" for v in vx_vals)
    print("\n    alpha* [deg]:")
    print(hdr)
    for i, kv in enumerate(k_vals):
        print(f"      {kv:>14.0f}  " +
              "".join(f"{math.degrees(SC['alpha_star'][i, j]):>12.4f}"
                      for j in range(len(vx_vals))))
    print("\n    |a_P| (等能量流形特征值的模; < 1 为被动自稳定):")
    print(hdr)
    for i, kv in enumerate(k_vals):
        print(f"      {kv:>14.0f}  " +
              "".join(f"{SC['abs_a_P'][i, j]:>12.6f}"
                      for j in range(len(vx_vals))))
    print("\n    所需摩擦系数 mu_req:")
    print(hdr)
    for i, kv in enumerate(k_vals):
        print(f"      {kv:>14.0f}  " +
              "".join(f"{SC['max_friction_ratio'][i, j]:>12.6f}"
                      for j in range(len(vx_vals))))
    ck("扫描全部格点求解成功", bool(SC["ok"].all()),
       f"{int(SC['ok'].sum())}/{SC['ok'].size} 格点")
    ck("扫描中同时存在被动稳定与不稳定区域 (特征值随 k, vx 连续变化)",
       0 < SC["n_stable"] < SC["ok"].size,
       f"|a_P| < 1 的格点数 = {SC['n_stable']}/{SC['ok'].size}, "
       f"min |a_P| = {np.nanmin(SC['abs_a_P']):.6f}, "
       f"max = {np.nanmax(SC['abs_a_P']):.6f}")
    # 扫描中心点必须与第 2/3 节结果一致
    i0, j0 = k_vals.index(4000.0), vx_vals.index(2.0)
    ck.near("扫描格点 (k=4000, vx*=2) 的 alpha* 与第 2 节一致",
            SC["alpha_star"][i0, j0], 1e-9, a_star)
    ck.near("扫描格点 (k=4000, vx*=2) 的 a_P 与第 5 节一致",
            SC["a_P"][i0, j0], 1e-7, L["a_P"])

    # ---------------------------------------------------------------- 10
    _hdr("自检总结")
    print(f"    通过 {ck.n_pass} 项, 失败 {ck.n_fail} 项")
    if ck.n_fail:
        for nm in ck.failures:
            print(f"      FAILED: {nm}")
        print("\n    *** SELF-CHECK FAILED ***")
        return 1
    print("\n    *** ALL CHECKS PASSED (0 errors) ***")
    return 0


if __name__ == "__main__":
    import sys as _sys

    np.set_printoptions(precision=12, linewidth=140, suppress=False)
    _sys.exit(_self_check())

