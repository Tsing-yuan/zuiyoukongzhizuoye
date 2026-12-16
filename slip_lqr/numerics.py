"""第二级：手写数值迭代。定步长 RK4（含状态转移矩阵）+ 二分法事件定位、牛顿法求固定点。"""
import numpy as np
from .model import stance_rhs, stance_jac, touchdown_state, apex_from_liftoff, liftoff_projection, Fall


def _f_aug(w, p):
    z = w[:4]
    Phi = w[4:].reshape(4, 4)
    return np.concatenate([stance_rhs(z, p), (stance_jac(z, p) @ Phi).ravel()])


def _rk4(w, h, p):
    k1 = _f_aug(w, p)
    k2 = _f_aug(w + 0.5 * h * k1, p)
    k3 = _f_aug(w + 0.5 * h * k2, p)
    k4 = _f_aug(w + h * k3, p)
    return w + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def stance_rk4(z0, p, h=1e-4, tmax=1.0):
    """定步长 RK4 积分支撑相；离地事件 r = l0 在最后一步内用二分法定位（每次试探都重新走一个部分 RK4 步）。"""
    w = np.concatenate([z0, np.eye(4).ravel()])
    t = 0.0
    gprev = -1e-300                      # 触地时 r = l0，随后立即压缩
    while t < tmax:
        wn = _rk4(w, h, p)
        gn = np.hypot(wn[0], wn[1]) - p.l0
        if gprev < 0.0 <= gn and t > 0.5 * h:
            lo, hi = 0.0, h
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                gm = np.hypot(*_rk4(w, mid, p)[:2]) - p.l0
                lo, hi = (mid, hi) if gm < 0 else (lo, mid)
            tau = 0.5 * (lo + hi)
            we = _rk4(w, tau, p)
            return t + tau, we[:4], we[4:].reshape(4, 4)
        w, t, gprev = wn, t + h, gn
    raise Fall("RK4: 支撑相未离地")


def apex_map_rk4(y0, vx0, s, p, h=1e-4):
    z_td, J1 = touchdown_state(y0, vx0, s, p)
    ts, z_lo, Phi = stance_rk4(z_td, p, h)
    x1, J3 = apex_from_liftoff(z_lo, p)
    Pi, _, _ = liftoff_projection(z_lo, p)
    M = J3 @ Pi @ Phi @ J1
    return x1, M[:, :2], M[:, 2:], ts


def fixed_point_newton(p, vx=2.0, y=0.58, s0=0.15, h=1e-4, tol=1e-13, maxit=30):
    """牛顿法：残差 F(s) = P_vx(y, vx; s) - vx，导数取变分法得到的 B_2。"""
    s, hist = s0, []
    for _ in range(maxit):
        x1, A, B, _ = apex_map_rk4(y, vx, s, p, h)
        F = x1[1] - vx
        hist.append((s, F))
        if abs(F) < tol:
            break
        s -= F / B[1, 0]
    return s, hist
