"""SLIP 单腿模型：腾空/支撑混合动力学、顶点返回映射及其线性化。

坐标约定
- 腾空相状态 (x, y, vx, vy)，y 为质心高度。
- 支撑相状态 z = (xi, eta, u, v)，xi = x - x_foot，eta = y，u = vx，v = vy。
- 控制量 s = x_foot - x_hip(触地时刻)，即落脚点相对髋部的水平前伸量 [m]，
  触地角 theta = asin(s / l0)（相对竖直方向，前伸为正）。
- 顶点（apex）截面 vy = 0；返回映射 P: (y_k, vx_k; s_k) -> (y_{k+1}, vx_{k+1})。
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class Params:
    m: float = 10.0      # 等效质量 [kg]
    k: float = 4000.0    # 腿刚度 [N/m]
    l0: float = 0.50     # 腿静长 [m]
    g: float = 9.81      # 重力加速度 [m/s^2]
    mu: float = 0.45      # 足底-地面静摩擦系数

    @property
    def s_max(self):
        """摩擦锥对应的最大前伸量 l0*sin(atan(mu))。"""
        return self.l0 * self.mu / np.sqrt(1.0 + self.mu ** 2)

    def scaled(self, lam):
        """Froude 相似缩放：长度乘 lam，质量与 g 不变，k 除以 lam。"""
        return replace(self, l0=self.l0 * lam, k=self.k / lam)


class Fall(Exception):
    """不可行步态：触地前已低于触地高度、支撑相未离地或离地后无上升速度。"""


# ---------------------------------------------------------------- 支撑相
def stance_rhs(z, p, k=None):
    xi, eta, u, v = z
    r = np.hypot(xi, eta)
    kk = p.k if k is None else k
    a = kk * (p.l0 - r) / (p.m * r)          # 弹簧力/质量/腿长
    return np.array([u, v, a * xi, a * eta - p.g])


def stance_jac(z, p, k=None):
    """支撑相向量场对 z 的 Jacobian（解析式，与 sym.py 的符号结果一致）。"""
    xi, eta, _, _ = z
    r = np.hypot(xi, eta)
    kk = p.k if k is None else k
    c = kk / p.m
    base = c * (p.l0 / r - 1.0)
    J = np.zeros((4, 4))
    J[0, 2] = J[1, 3] = 1.0
    J[2, 0] = base - c * p.l0 * xi * xi / r ** 3
    J[2, 1] = -c * p.l0 * xi * eta / r ** 3
    J[3, 0] = J[2, 1]
    J[3, 1] = base - c * p.l0 * eta * eta / r ** 3
    return J


def _aug_rhs(t, w, p):
    z = w[:4]
    Phi = w[4:].reshape(4, 4)
    return np.concatenate([stance_rhs(z, p), (stance_jac(z, p) @ Phi).ravel()])


def _liftoff(t, w, p):
    return np.hypot(w[0], w[1]) - p.l0
_liftoff.terminal = True
_liftoff.direction = 1


def _collapse(t, w, p):
    return w[1] - 0.2 * p.l0
_collapse.terminal = True
_collapse.direction = -1


def integrate_stance(z0, p, rtol=1e-11, atol=1e-12, method="DOP853", stm=True, dense=False):
    """从触地状态积分到离地 (r = l0, dr/dt > 0)，可同时积分状态转移矩阵 Phi。"""
    w0 = np.concatenate([z0, np.eye(4).ravel()]) if stm else np.asarray(z0, float)
    fun = _aug_rhs if stm else (lambda t, w, p: stance_rhs(w, p))
    sol = solve_ivp(fun, (0.0, 2.0), w0, method=method, rtol=rtol, atol=atol,
                    events=(_liftoff, _collapse), args=(p,), dense_output=dense)
    if sol.t_events[0].size == 0:
        raise Fall("支撑相未离地")
    ts = sol.t_events[0][0]
    w = sol.y_events[0][0]
    return ts, w[:4], (w[4:].reshape(4, 4) if stm else None), sol


# ---------------------------------------------------------------- 三段解析映射的 Jacobian
def touchdown_state(y0, vx0, s, p):
    """顶点 -> 触地（腾空下落段，解析）。返回支撑相初值 z_td 与 dz_td/d(y0, vx0, s)。"""
    if abs(s) >= p.l0:
        raise Fall("落脚点超出腿长")
    eta = np.sqrt(p.l0 ** 2 - s ** 2)
    if y0 <= eta:
        raise Fall("顶点低于触地高度")
    v = -np.sqrt(2.0 * p.g * (y0 - eta))
    z = np.array([-s, eta, vx0, v])
    J1 = np.zeros((4, 3))
    J1[0, 2] = -1.0                      # d xi / d s
    J1[1, 2] = -s / eta                  # d eta / d s
    J1[2, 1] = 1.0                       # d u / d vx0
    J1[3, 0] = p.g / v                   # d v / d y0
    J1[3, 2] = p.g * s / (v * eta)       # d v / d s
    return z, J1


def liftoff_projection(z_lo, p):
    """离地事件的时间修正：J2 = (I - f grad_g^T / (grad_g^T f)) Phi 中的投影矩阵。"""
    f = stance_rhs(z_lo, p)
    r = np.hypot(z_lo[0], z_lo[1])
    gg = np.array([z_lo[0] / r, z_lo[1] / r, 0.0, 0.0])
    return np.eye(4) - np.outer(f, gg) / (gg @ f), f, gg


def apex_from_liftoff(z_lo, p):
    """离地 -> 下一顶点（腾空上升段，解析）。"""
    _, eta, u, v = z_lo
    if v <= 0.0:
        raise Fall("离地竖直速度非正")
    y1 = eta + v * v / (2.0 * p.g)
    J3 = np.array([[0.0, 1.0, 0.0, v / p.g],
                   [0.0, 0.0, 1.0, 0.0]])
    return np.array([y1, u]), J3


# ---------------------------------------------------------------- 返回映射
def apex_map(y0, vx0, s, p, jac=False, **kw):
    """单步顶点返回映射。jac=True 时返回 A (2x2)、B (2x1) 及离地角梯度等附加信息。"""
    z_td, J1 = touchdown_state(y0, vx0, s, p)
    ts, z_lo, Phi, sol = integrate_stance(z_td, p, stm=jac, **kw)
    x1, J3 = apex_from_liftoff(z_lo, p)
    t1 = -z_td[3] / p.g
    t2 = z_lo[3] / p.g
    info = {"z_td": z_td, "z_lo": z_lo, "t_flight_down": t1, "t_stance": ts,
            "t_flight_up": t2, "T": t1 + ts + t2,
            "theta_td": np.arcsin(s / p.l0),
            "theta_lo": np.arctan2(z_lo[0], z_lo[1]), "sol": sol}
    if not jac:
        return x1, info
    Pi, f, gg = liftoff_projection(z_lo, p)
    J2 = Pi @ Phi
    M = J3 @ J2 @ J1                      # 2x3
    A, B = M[:, :2], M[:, 2:]
    r = np.hypot(z_lo[0], z_lo[1])
    grad_th_lo = np.array([z_lo[1] / r ** 2, -z_lo[0] / r ** 2, 0.0, 0.0])
    info.update(J1=J1, J2=J2, J3=J3, Phi=Phi, Pi=Pi,
                dtheta_lo=grad_th_lo @ J2 @ J1,          # d theta_lo / d (y0, vx0, s)
                dts=-(gg @ Phi @ J1) / (gg @ f))         # d t_stance / d (y0, vx0, s)
    return x1, A, B, info


def apex_map_stiff(y0, vx0, s, w, p, rtol=1e-12, atol=1e-13):
    """双输入返回映射（第 9 章）：压缩段刚度 k，伸展段（dr/dt >= 0）刚度 k(1+w)。
    返回下一顶点 (y, vx) 与伸展段多储存的弹性能 k w (l0 - r_min)^2 / 2。"""
    z_td, _ = touchdown_state(y0, vx0, s, p)

    def bottom(t, z):
        return z[0] * z[2] + z[1] * z[3]            # r dr/dt
    bottom.terminal, bottom.direction = True, 1

    def lo(t, z):
        return np.hypot(z[0], z[1]) - p.l0
    lo.terminal, lo.direction = True, 1
    s1 = solve_ivp(lambda t, z: stance_rhs(z, p), (0, 1), z_td, method="DOP853", rtol=rtol, atol=atol, events=bottom)
    if s1.t_events[0].size == 0:
        raise Fall("支撑相未到最大压缩")
    zb = s1.y_events[0][0]
    kd = p.k * (1 + w)
    s2 = solve_ivp(lambda t, z: stance_rhs(z, p, kd), (0, 1), zb, method="DOP853", rtol=rtol, atol=atol, events=lo)
    if s2.t_events[0].size == 0:
        raise Fall("未离地")
    z = s2.y_events[0][0]
    if z[3] <= 0:
        raise Fall("离地竖直速度非正")
    r_min = np.hypot(zb[0], zb[1])
    return np.array([z[1] + z[3] ** 2 / (2 * p.g), z[2]]), 0.5 * p.k * w * (p.l0 - r_min) ** 2


def fd_jacobian(y0, vx0, s, p, eps=1e-6, **kw):
    """中心差分 Jacobian，用于核对变分法结果。"""
    base = np.array([y0, vx0, s])
    M = np.zeros((2, 3))
    for j in range(3):
        d = np.zeros(3); d[j] = eps
        fp, _ = apex_map(*(base + d), p, **kw)
        fm, _ = apex_map(*(base - d), p, **kw)
        M[:, j] = (fp - fm) / (2 * eps)
    return M[:, :2], M[:, 2:]


def energy_apex(y, vx, p):
    return 0.5 * p.m * vx ** 2 + p.m * p.g * y


def energy_stance(z, p, k=None):
    xi, eta, u, v = z
    kk = p.k if k is None else k
    r = np.hypot(xi, eta)
    return 0.5 * p.m * (u * u + v * v) + p.m * p.g * eta + 0.5 * kk * (p.l0 - r) ** 2


def y_on_level(E, vx, p):
    """给定能量与顶点水平速度，求顶点高度（等能量面上的约束）。"""
    return (E - 0.5 * p.m * vx ** 2) / (p.m * p.g)


def grf(z, p, k=None):
    """支撑相地面反力 (Fx, Fy)。"""
    xi, eta, _, _ = z
    r = np.hypot(xi, eta)
    kk = p.k if k is None else k
    F = kk * (p.l0 - r)
    return F * xi / r, F * eta / r
