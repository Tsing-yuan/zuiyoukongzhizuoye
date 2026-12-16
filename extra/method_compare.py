"""方法对照小案例 (e)：同一个连续时间最优控制问题，分别用直接多重打靶、梯形配点、Hermite–Simpson 配点、
LGR 伪谱和间接打靶（PMP）求解，比较精度与速度。

问题：定高度减速（顶点 y* 不变、vx = vx* - 0.3 m/s）之后的那一个支撑相。落脚量 s 取第 4 章 LQR（带能量前馈）
在这一顶点给出的值，支撑相内腿刚度可连续调节为 k(1+u(t))：
    min  J = int_0^T u^2 dt
    s.t. 支撑相动力学（足点在原点），z(0) = 触地状态，r(T) = l0，E(T) = E*，vx(T) = vx*，vy(T) >= 0，T 自由。
r(T) = l0 时弹簧势能为零，E(T) = E* 且 vx(T) = vx* 使下一顶点正好回到 (y*, vx*)。
时间缩放 t = T tau，tau in [0, 1]，T 作为决策变量。副算例另加 |u| <= u_max 并让它起作用。
"""
import os
import platform
import time

import numpy as np
import casadi as ca
from numpy.polynomial import legendre as leg
from scipy.integrate import solve_ivp
from scipy.optimize import root, brentq

from common import save, dump, C, TEXTW
from slip_lqr.model import touchdown_state, integrate_stance, energy_apex
from slip_lqr.sim import nominal, lqr_policy, design_weights

DV = -0.30                       # 定高度减速冲击
U_SAT = 0.20                     # 副算例的控制界
NS = [5, 10, 20, 40, 80]         # 打靶与配点的区间数
NP = [6, 8, 10, 14, 18, 24, 32]  # LGR 配点数
M_RK4 = 4                        # 多重打靶每段的固定 RK4 子步数
REPS = 5                         # 计时重复次数（另有 1 次热身）
N_SHOW = 10                      # 图 (a) 展示的离散度
N_GUESS = 24                     # 间接法初值取这个配点数的 LGR 解
IPOPT = {"print_time": False, "ipopt": {"print_level": 0, "sb": "yes", "tol": 1e-12, "max_iter": 2000}}
TOL_ODE = dict(rtol=1e-12, atol=1e-13)
METHODS = ["ms", "trap", "hs", "lgr"]
LABEL = {"ms": "多重打靶", "trap": "梯形配点", "hs": "Hermite–Simpson", "lgr": "LGR 伪谱", "ref": "间接法（参考）"}
MARK = {"ms": "s", "trap": "o", "hs": "^", "lgr": "D"}
COL = {"ms": C[0], "trap": C[1], "hs": C[4], "lgr": C[3]}


# ---------------------------------------------------------------- 问题
class Problem:
    def __init__(self, umax=None, terminal=("r", "E", "vx"), s=None):
        nom = nominal()
        p = nom["p"]
        self.nom, self.p = nom, p
        self.k, self.m, self.l0, self.g = p.k, p.m, p.l0, p.g
        self.Es, self.vxs, self.ys = nom["E"], nom["vx"], nom["y"]
        self.y0, self.vx0 = nom["y"], nom["vx"] + DV
        self.E0 = energy_apex(self.y0, self.vx0, p)
        if s is None:
            q, r = design_weights(nom)
            s = lqr_policy(nom, q, r)(0, self.y0, self.vx0, self.E0)
        self.s = float(s)
        self.z0, _ = touchdown_state(self.y0, self.vx0, self.s, p)
        self.ts, self.zlo_passive, _, self.passive = integrate_stance(self.z0, p, stm=False, dense=True)
        self.umax = umax
        self.terminal = tuple(terminal)
        self._casadi()

    def _casadi(self):
        z = ca.SX.sym("z", 4)
        u = ca.SX.sym("u")
        lam = ca.SX.sym("lam", 4)
        r = ca.sqrt(z[0] ** 2 + z[1] ** 2)
        a = self.k * (1 + u) * (self.l0 - r) / (self.m * r)
        f = ca.vertcat(z[2], z[3], a * z[0], a * z[1] - self.g)
        E = 0.5 * self.m * (z[2] ** 2 + z[3] ** 2) + self.m * self.g * z[1]
        parts = {"r": r - self.l0, "E": E / self.Es - 1.0, "vx": z[2] - self.vxs}
        psi = ca.vertcat(*[parts[c] for c in self.terminal])
        H = u ** 2 + ca.dot(lam, f)
        self.f = ca.Function("f", [z, u], [f])
        self.psi = ca.Function("psi", [z], [psi])
        self.psi_z = ca.Function("psi_z", [z], [ca.jacobian(psi, z)])
        self.H = ca.Function("H", [z, lam, u], [H])
        self.mHz = ca.Function("mHz", [z, lam, u], [-ca.jacobian(H, z).T])   # 协态方程右端的独立参照（自动微分）
        self.Hu = ca.Function("Hu", [z, lam, u], [ca.jacobian(H, u)])

    def f_np(self, z, u):
        r = np.hypot(z[0], z[1])
        a = self.k * (1 + u) * (self.l0 - r) / (self.m * r)
        return np.array([z[2], z[3], a * z[0], a * z[1] - self.g])

    def energy(self, z):
        return 0.5 * self.m * (z[2] ** 2 + z[3] ** 2) + self.m * self.g * z[1]

    def guess(self, tau):
        return self.passive.sol(np.asarray(tau) * self.ts)[:4]

    def u_bounds(self):
        return (-self.umax, self.umax) if self.umax else (-np.inf, np.inf)


# ---------------------------------------------------------------- 公用：NLP 求解与计时
def run_nlp(w, J, g, lbw, ubw, lbg, ubg, w0, reps=None):
    reps = REPS if reps is None else reps
    solver = ca.nlpsol("solver", "ipopt", {"x": w, "f": J, "g": g}, IPOPT)
    args = dict(x0=w0, lbx=lbw, ubx=ubw, lbg=lbg, ubg=ubg)
    sol = solver(**args)                                        # 热身
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        sol = solver(**args)
        times.append(time.perf_counter() - t0)
    st = solver.stats()
    info = dict(time_ms=1e3 * float(np.median(times)), iters=int(st["iter_count"]),
                status=st["return_status"], success=bool(st["success"]), nvar=int(w.numel()), ncon=int(g.numel()))
    return {k: np.array(v).ravel() for k, v in sol.items()}, info


def _flat(v, n):
    v = np.asarray(v, float)
    return np.full(n, float(v)) if v.ndim == 0 else v.ravel(order="F")     # 与 ca.vec 一致：按列展开


class Builder:
    """按顺序登记决策变量及其上下界、初值。"""
    def __init__(self):
        self.w, self.lb, self.ub, self.w0 = [], [], [], []

    def add(self, sym, lb, ub, w0):
        n = sym.numel()
        self.w.append(ca.vec(sym))
        self.lb.append(_flat(lb, n)); self.ub.append(_flat(ub, n)); self.w0.append(_flat(w0, n))

    def done(self):
        return ca.vertcat(*self.w), np.concatenate(self.lb), np.concatenate(self.ub), np.concatenate(self.w0)


def state_bounds(P, ncol):
    lb = -np.inf * np.ones((4, ncol))
    ub = np.inf * np.ones((4, ncol))
    lb[:, 0] = ub[:, 0] = P.z0          # 初态固定
    lb[3, -1] = 0.0                     # vy(T) >= 0
    return lb, ub


def finish(P, b, J, defects, zN):
    g = ca.vertcat(*defects, P.psi(zN))
    w, lbw, ubw, w0 = b.done()
    ng = g.numel()
    sol, info = run_nlp(w, J, g, lbw, ubw, np.zeros(ng), np.zeros(ng), w0)
    npsi = len(P.terminal)
    info["nu"] = sol["lam_g"][-npsi:]
    return sol, info


# ---------------------------------------------------------------- 1. 直接多重打靶（u 分段常值，每段 M 步定步长 RK4）
def solve_ms(P, N, M=M_RK4):
    z, u, T = ca.SX.sym("z", 4), ca.SX.sym("u"), ca.SX.sym("T")
    dt = T / (N * M)
    x = z
    for _ in range(M):
        k1 = P.f(x, u); k2 = P.f(x + dt / 2 * k1, u); k3 = P.f(x + dt / 2 * k2, u); k4 = P.f(x + dt * k3, u)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    F = ca.Function("F", [z, u, T], [x])
    Z, U, Tv = ca.SX.sym("Z", 4, N + 1), ca.SX.sym("U", 1, N), ca.SX.sym("T")
    tau = np.linspace(0, 1, N + 1)
    b = Builder()
    lbz, ubz = state_bounds(P, N + 1)
    b.add(Z, lbz, ubz, P.guess(tau))
    ul, uh = P.u_bounds()
    b.add(U, ul, uh, 0.0)
    b.add(Tv, 0.5 * P.ts, 2.0 * P.ts, P.ts)
    defects = [F(Z[:, k], U[k], Tv) - Z[:, k + 1] for k in range(N)]
    J = Tv / N * ca.sumsqr(U)
    sol, info = finish(P, b, J, defects, Z[:, N])
    x = sol["x"]
    Uv = x[4 * (N + 1):4 * (N + 1) + N]
    Tval = x[-1]
    pieces = [(tau[k], tau[k + 1], (lambda tt, c=Uv[k]: c + 0.0 * tt)) for k in range(N)]
    return dict(J=float(sol["f"][0]), T=float(Tval), pieces=pieces, nodes=(tau[:-1] + 0.5 / N, Uv), **info)


# ---------------------------------------------------------------- 2. 梯形配点（u 分段线性）
def solve_trap(P, N):
    Z, U, Tv = ca.SX.sym("Z", 4, N + 1), ca.SX.sym("U", 1, N + 1), ca.SX.sym("T")
    tau = np.linspace(0, 1, N + 1)
    h = 1.0 / N
    b = Builder()
    lbz, ubz = state_bounds(P, N + 1)
    b.add(Z, lbz, ubz, P.guess(tau))
    ul, uh = P.u_bounds()
    b.add(U, ul, uh, 0.0)
    b.add(Tv, 0.5 * P.ts, 2.0 * P.ts, P.ts)
    Fk = [P.f(Z[:, k], U[k]) for k in range(N + 1)]
    defects = [Z[:, k + 1] - Z[:, k] - Tv * h / 2 * (Fk[k] + Fk[k + 1]) for k in range(N)]
    J = Tv * h * (ca.sumsqr(U) - 0.5 * (U[0] ** 2 + U[N] ** 2))
    sol, info = finish(P, b, J, defects, Z[:, N])
    x = sol["x"]
    Uv = x[4 * (N + 1):5 * (N + 1)]
    pieces = [(tau[k], tau[k + 1], (lambda tt, a=tau[k], u0=Uv[k], u1=Uv[k + 1]: u0 + (u1 - u0) * (tt - a) * N))
              for k in range(N)]
    return dict(J=float(sol["f"][0]), T=float(x[-1]), pieces=pieces, nodes=(tau, Uv), **info)


# ---------------------------------------------------------------- 3. Hermite–Simpson 配点（分离形式，u 分段二次）
def solve_hs(P, N):
    Z, Zm = ca.SX.sym("Z", 4, N + 1), ca.SX.sym("Zm", 4, N)
    U, Um, Tv = ca.SX.sym("U", 1, N + 1), ca.SX.sym("Um", 1, N), ca.SX.sym("T")
    tau = np.linspace(0, 1, N + 1)
    h = 1.0 / N
    b = Builder()
    lbz, ubz = state_bounds(P, N + 1)
    b.add(Z, lbz, ubz, P.guess(tau))
    b.add(Zm, -np.inf, np.inf, P.guess(tau[:-1] + h / 2))
    ul, uh = P.u_bounds()
    b.add(U, ul, uh, 0.0)
    b.add(Um, ul, uh, 0.0)
    b.add(Tv, 0.5 * P.ts, 2.0 * P.ts, P.ts)
    Fk = [Tv * P.f(Z[:, k], U[k]) for k in range(N + 1)]
    defects, J = [], 0
    for k in range(N):
        fm = Tv * P.f(Zm[:, k], Um[k])
        defects.append(Zm[:, k] - 0.5 * (Z[:, k] + Z[:, k + 1]) - h / 8 * (Fk[k] - Fk[k + 1]))
        defects.append(Z[:, k + 1] - Z[:, k] - h / 6 * (Fk[k] + 4 * fm + Fk[k + 1]))
        J += Tv * h / 6 * (U[k] ** 2 + 4 * Um[k] ** 2 + U[k + 1] ** 2)
    sol, info = finish(P, b, J, defects, Z[:, N])
    x = sol["x"]
    o = 4 * (N + 1) + 4 * N
    Uv, Umv = x[o:o + N + 1], x[o + N + 1:o + 2 * N + 1]

    def quad(tt, a, u0, um, u1):
        s = (tt - a) * N                                   # 区间内局部坐标 0..1
        return u0 * (1 - s) * (1 - 2 * s) + 4 * um * s * (1 - s) + u1 * s * (2 * s - 1)
    pieces = [(tau[k], tau[k + 1], (lambda tt, a=tau[k], u0=Uv[k], um=Umv[k], u1=Uv[k + 1]: quad(tt, a, u0, um, u1)))
              for k in range(N)]
    tn = np.sort(np.concatenate([tau, tau[:-1] + h / 2]))
    un = np.empty(2 * N + 1); un[0::2] = Uv; un[1::2] = Umv
    return dict(J=float(sol["f"][0]), T=float(x[-1]), pieces=pieces, nodes=(tn, un), **info)


# ---------------------------------------------------------------- 4. LGR 伪谱（n 个 Radau 配点 + 非配点终点）
def lgr_nodes(n):
    c = np.zeros(n + 1); c[n - 1] = 1.0; c[n] = 1.0              # P_{n-1} + P_n 的根，含 -1
    x = np.sort(leg.legroots(c).real)
    Pn1 = leg.legval(x, np.eye(n)[n - 1])
    w = (1 - x) / (n ** 2 * Pn1 ** 2)
    w[0] = 2.0 / n ** 2
    return x, w


def bary_weights(x):
    d = x[:, None] - x[None, :]
    np.fill_diagonal(d, 1.0)
    return 1.0 / d.prod(axis=1)


def diff_matrix(x):
    b = bary_weights(x)
    d = x[:, None] - x[None, :]
    np.fill_diagonal(d, 1.0)
    D = (b[None, :] / b[:, None]) / d
    np.fill_diagonal(D, 0.0)
    np.fill_diagonal(D, -D.sum(axis=1))
    return D


def bary_eval(x, y, t):
    """重心 Lagrange 插值：节点 x、值 y，在 t 处求值。"""
    b = bary_weights(x)
    t = np.atleast_1d(np.asarray(t, float))
    d = t[:, None] - x[None, :]
    hit = np.isclose(d, 0.0, atol=1e-15)
    d[hit] = 1.0
    c = b[None, :] / d
    out = (c @ np.asarray(y, float)) / c.sum(axis=1)
    rows, cols = np.nonzero(hit)
    out[rows] = np.asarray(y, float)[cols]
    return out


def solve_lgr(P, n):
    xc, wq = lgr_nodes(n)
    xa = np.append(xc, 1.0)
    D = diff_matrix(xa)[:n, :]                                    # n x (n+1)
    tau = (xa + 1) / 2
    X, U, Tv = ca.SX.sym("X", 4, n + 1), ca.SX.sym("U", 1, n), ca.SX.sym("T")
    b = Builder()
    lbz, ubz = state_bounds(P, n + 1)
    b.add(X, lbz, ubz, P.guess(tau))
    ul, uh = P.u_bounds()
    b.add(U, ul, uh, 0.0)
    b.add(Tv, 0.5 * P.ts, 2.0 * P.ts, P.ts)
    Fm = P.f.map(n)(X[:, :n], U)
    defects = [ca.vec(ca.mtimes(X, D.T) - Tv / 2 * Fm)]
    J = Tv / 2 * ca.dot(ca.DM(wq), U.T ** 2)
    sol, info = finish(P, b, J, defects, X[:, n])
    x = sol["x"]
    Xv = x[:4 * (n + 1)].reshape(n + 1, 4).T
    Uv = x[4 * (n + 1):4 * (n + 1) + n]
    tc = (xc + 1) / 2
    pieces = [(0.0, 1.0, (lambda tt, tc=tc, Uv=Uv: bary_eval(tc, Uv, tt)[0] if np.ndim(tt) == 0 else bary_eval(tc, Uv, tt)))]
    zf = lambda tt, ta=tau, Xv=Xv: np.array([bary_eval(ta, Xv[i], tt) for i in range(4)])
    return dict(J=float(sol["f"][0]), T=float(x[-1]), pieces=pieces, nodes=(tc, Uv), zfun=zf, **info)


SOLVERS = {"ms": solve_ms, "trap": solve_trap, "hs": solve_hs, "lgr": solve_lgr}


def u_eval(pieces, tau):
    """按各方法自身含义在 tau 处取控制（分段函数取右连续，tau 夹到 [0, 1]）。"""
    tau = np.clip(np.atleast_1d(np.asarray(tau, float)), 0.0, 1.0)
    out = np.empty_like(tau)
    edges = np.array([pc[0] for pc in pieces])
    idx = np.clip(np.searchsorted(edges, tau, side="right") - 1, 0, len(pieces) - 1)
    for j in np.unique(idx):
        m = idx == j
        out[m] = pieces[j][2](tau[m])
    return out


# ---------------------------------------------------------------- 可实现性：把控制加到真实动力学上重新积分到 r = l0
def resimulate(P, pieces, T):
    def lo(t, z):
        return np.hypot(z[0], z[1]) - P.l0
    lo.terminal, lo.direction = True, 1
    z = P.z0.copy()
    for j, (a, bnd, fun) in enumerate(pieces):
        last = j == len(pieces) - 1
        t_end = 3.0 * T if last else bnd * T

        def rhs(t, zz, fun=fun, bnd=bnd):
            tt = min(t / T, bnd)
            return P.f_np(zz, float(fun(tt)))
        s = solve_ivp(rhs, (a * T, t_end), z, method="DOP853", events=lo, **TOL_ODE)
        if s.t_events[0].size:
            zl, tl = s.y_events[0][0], s.t_events[0][0]
            break
        z = s.y[:, -1]
    else:
        raise RuntimeError("重新积分未离地")
    return dict(t_lo=tl, dE=abs(P.energy(zl) - P.Es) / P.Es, dvx=abs(zl[2] - P.vxs), vy=zl[3])


# ---------------------------------------------------------------- 间接法（PMP）
# H = u^2 + lam^T f(z, u)；f = (vx, vy, a x, a y - g)，a = k(1+u)(l0-r)/(m r)。
# 控制律 dH/du = 0：u = -(phi/2)(lam3 x + lam4 y)，phi = k(l0-r)/(m r)；有界时取饱和。
# 协态 dlam/dt = -dH/dz；终端 lam(T) = psi_z^T nu；自由终端时刻 H(T) = 0（自治问题 H 沿最优轨迹恒为 0）。
def control_law(P, z, lam):
    r = np.hypot(z[0], z[1])
    phi = P.k * (P.l0 - r) / (P.m * r)
    u = -0.5 * phi * (lam[2] * z[0] + lam[3] * z[1])
    return float(np.clip(u, -P.umax, P.umax)) if P.umax else u


def costate_rhs(P, z, lam, u):
    """-dH/dz（手写）。"""
    x, y = z[0], z[1]
    r = np.hypot(x, y)
    a = P.k * (1 + u) * (P.l0 - r) / (P.m * r)
    c = P.k * (1 + u) * P.l0 / (P.m * r ** 3)
    ax, ay = -c * x, -c * y                                     # da/dx, da/dy
    return np.array([-(lam[2] * (a + x * ax) + lam[3] * y * ax),
                     -(lam[2] * x * ay + lam[3] * (a + y * ay)),
                     -lam[0],
                     -lam[1]])


def pmp_rhs(tau, Y, T, P, costate):
    z, lam = Y[:4], Y[4:8]
    u = control_law(P, z, lam)
    return T * np.concatenate([P.f_np(z, u), costate(P, z, lam, u), [u * u]])


def pmp_integrate(P, prm, costate=costate_rhs, dense=False, **tol):
    lam0, T = prm[:4], prm[4]
    Y0 = np.concatenate([P.z0, lam0, [0.0]])
    return solve_ivp(pmp_rhs, (0.0, 1.0), Y0, method="DOP853", args=(T, P, costate), dense_output=dense,
                     **(tol or TOL_ODE))


def pmp_residual(P, prm, costate=costate_rhs, **tol):
    npsi = len(P.terminal)
    T, nu = prm[4], prm[5:5 + npsi]
    s = pmp_integrate(P, prm, costate, **tol)
    Y = s.y[:, -1]
    z, lam = Y[:4], Y[4:8]
    u = control_law(P, z, lam)
    psi = np.array(P.psi(z)).ravel()
    trans = lam - np.array(P.psi_z(z)).T @ nu
    H = float(P.H(z, lam, u))
    return np.concatenate([psi, trans, [H]])


def costate_guess(P, d):
    """由直接法（LGR）的解给间接法初值：T 与终端乘子 nu 取自 NLP，lam(0) 沿该解反向积分协态方程得到。"""
    T, nu = d["T"], d["nu"]
    zT = d["zfun"](1.0)[:, 0]
    lamT = np.array(P.psi_z(zT)).T @ nu

    def rhs(tau, lam):
        z = d["zfun"](tau)[:, 0]
        return T * costate_rhs(P, z, lam, float(u_eval(d["pieces"], tau)[0]))
    s = solve_ivp(rhs, (1.0, 0.0), lamT, method="DOP853", rtol=1e-10, atol=1e-12)
    return np.concatenate([s.y[:, -1], [T], nu])


def solve_indirect(P, prm0, costate=costate_rhs, maxfev=400, **tol):
    sol = root(lambda q: pmp_residual(P, q, costate, **tol), prm0, method="hybr",
               options={"xtol": 1e-13, "maxfev": maxfev})
    res = pmp_residual(P, sol.x, costate, **tol)
    return sol.x, res, sol


def pmp_check(P, prm, costate=costate_rhs, n=401):
    """沿间接解核验必要条件（与手写协态方程独立）：
    - 协态方程：轨迹上 dlam/dt（对稠密输出作五点中心差分）与 CasADi 自动微分得到的 -dH/dz 之差；
    - 状态方程：dz/dt 与 f 之差；H(t) 沿轨迹的最大偏离（应恒为 0）；dH/du（未饱和处）；横截条件与终端条件。
    差分模板跨过饱和切换点的样本点不计入协态与状态残差（那里轨迹只有一阶导数连续）。"""
    s = pmp_integrate(P, prm, costate, dense=True)
    T = prm[4]
    tau = np.linspace(0.01, 0.99, n)
    dl = 1e-3                                                   # 五点中心差分（四阶）
    Y = s.sol(tau)
    St = [s.sol(tau + j * dl) for j in (-2, -1, 1, 2)]
    dY = (8 * (St[2] - St[1]) - (St[3] - St[0])) / (12 * dl) / T
    lam_scale = np.abs(Y[4:8]).max()
    sat = lambda W, i: P.umax is not None and abs(control_law(P, W[:4, i], W[4:8, i])) >= P.umax
    co, st, Hs, Hu = [], [], [], []
    for i in range(n):
        z, lam = Y[:4, i], Y[4:8, i]
        u = control_law(P, z, lam)
        Hs.append(float(P.H(z, lam, u)))
        if len({sat(W, i) for W in St + [Y]}) > 1:
            continue
        co.append(np.abs(dY[4:8, i] - np.array(P.mHz(z, lam, u)).ravel()).max())
        st.append(np.abs(dY[:4, i] - P.f_np(z, u)).max())
        if not P.umax or abs(u) < P.umax:
            Hu.append(abs(float(P.Hu(z, lam, u))))
    res = pmp_residual(P, prm, costate)
    npsi = len(P.terminal)
    return dict(costate_res=float(max(co) / lam_scale), state_res=float(max(st)),
                H_max=float(np.abs(Hs).max()), Hu_max=float(max(Hu)), psi_res=float(np.abs(res[:npsi]).max()),
                trans_res=float(np.abs(res[npsi:npsi + 4]).max()), H_T=float(abs(res[-1])), J=float(s.y[8, -1]))


def indirect_solution(P, prm):
    """参考解在 tau 网格上的控制与状态（稠密输出）。"""
    s = pmp_integrate(P, prm, dense=True)

    def uref(tau):
        Y = s.sol(np.atleast_1d(tau))
        return np.array([control_law(P, Y[:4, i], Y[4:8, i]) for i in range(Y.shape[1])])
    return s, uref


# ---------------------------------------------------------------- 对照：只在伸展段取常值刚度 k(1+w)
def s07_profile(P):
    def bottom(t, z):
        return z[0] * z[2] + z[1] * z[3]
    bottom.terminal, bottom.direction = True, 1

    def lo(t, z):
        return np.hypot(z[0], z[1]) - P.l0
    lo.terminal, lo.direction = True, 1
    s1 = solve_ivp(lambda t, z: P.f_np(z, 0.0), (0, 1), P.z0, method="DOP853", events=bottom, **TOL_ODE)
    tb, zb = s1.t_events[0][0], s1.y_events[0][0]

    def ext(w):
        s2 = solve_ivp(lambda t, z: P.f_np(z, w), (tb, 1), zb, method="DOP853", events=lo, **TOL_ODE)
        return s2.t_events[0][0], s2.y_events[0][0]
    w = brentq(lambda w: P.energy(ext(w)[1]) - P.Es, 0.0, 2.0, xtol=1e-14)
    tl, zl = ext(w)
    return dict(w=w, t_bottom=tb, t_lo=tl, J=w * w * (tl - tb), vx_lo=zl[2], vy_lo=zl[3])


# ---------------------------------------------------------------- 扫描
def sweep(P, uref, Jref, Tref, tag):
    out, keep = {}, {}
    tg = np.linspace(0, 1, 2001)
    ug = uref(tg)
    for mth in METHODS:
        rec = {k: [] for k in ["N", "J", "T", "J_err", "T_err", "u_err", "dE", "dvx", "time_ms", "iters",
                               "nvar", "ncon", "status", "success", "u_min", "u_max"]}
        for N in (NP if mth == "lgr" else NS):
            d = SOLVERS[mth](P, N)
            if not d["success"]:
                print(f"[{tag}] {mth} N={N}: IPOPT {d['status']}")
            rs = resimulate(P, d["pieces"], d["T"])
            uu = u_eval(d["pieces"], tg)
            vals = dict(N=N, J=d["J"], T=d["T"], J_err=abs(d["J"] - Jref) / Jref, T_err=abs(d["T"] - Tref) / Tref,
                        u_err=float(np.abs(uu - ug).max()), dE=rs["dE"], dvx=rs["dvx"], time_ms=d["time_ms"],
                        iters=d["iters"], nvar=d["nvar"], ncon=d["ncon"], status=d["status"], success=d["success"],
                        u_min=float(uu.min()), u_max=float(uu.max()))
            for k, v in vals.items():
                rec[k].append(v)
            keep[mth, N] = d
            print(f"[{tag}] {mth:4s} N={N:3d} J={d['J']:.10e} errJ={vals['J_err']:.2e} errT={vals['T_err']:.2e} "
                  f"erru={vals['u_err']:.2e} dE={rs['dE']:.2e} {d['time_ms']:.1f}ms it={d['iters']}", flush=True)
        out[mth] = rec
    return out, keep


def order(N, e, last=3, ok=None):
    ok = np.ones(len(N), bool) if ok is None else np.asarray(ok, bool)
    N, e = np.asarray(N, float)[ok][-last:], np.asarray(e, float)[ok][-last:]
    return float(-np.polyfit(np.log(N), np.log(e), 1)[0])


def machine_info():
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    import scipy
    return dict(cpu=cpu, system=f"{platform.system()} {platform.release()}", python=platform.python_version(),
                casadi=ca.__version__, numpy=np.__version__, scipy=scipy.__version__, cpu_count=os.cpu_count(),
                note=f"IPOPT 线性求解器 MUMPS；计时为热身后 {REPS} 次求解的中位数，只含求解调用，不含建模")


def solve_case(P, tag):
    """参考解（间接法，初值取 LGR n=24 的解）+ 四种直接法扫描。"""
    d0 = solve_lgr(P, N_GUESS)
    prm0 = costate_guess(P, d0)
    prm, res, rt = solve_indirect(P, prm0)
    times = []
    for _ in range(REPS + 1):
        t0 = time.perf_counter()
        solve_indirect(P, prm0)
        times.append(time.perf_counter() - t0)
    chk = pmp_check(P, prm)
    _, uref = indirect_solution(P, prm)
    npsi = len(P.terminal)
    ref = dict(J=chk["J"], T=float(prm[4]), lam0=prm[:4], nu=prm[5:5 + npsi], resid=float(np.abs(res).max()),
               nfev=int(rt.nfev), time_ms=1e3 * float(np.median(times[1:])), J_lgr24=d0["J"],
               J_vs_lgr24=abs(d0["J"] - chk["J"]) / chk["J"], guess_err=float(np.abs(prm0 - prm).max() / np.abs(prm).max()),
               **{k: v for k, v in chk.items() if k != "J"})
    print(f"[{tag}] 间接法 J={ref['J']:.12e} T={ref['T']:.10f} resid={ref['resid']:.1e} nfev={ref['nfev']} "
          f"costate_res={chk['costate_res']:.1e} H_max={chk['H_max']:.1e} |J-J_lgr24|/J={ref['J_vs_lgr24']:.1e}", flush=True)
    sw, keep = sweep(P, uref, ref["J"], ref["T"], tag)
    return ref, sw, keep, prm, uref


def sensitivity(P, prm_star, prm_lgr, Jref, n_trial=8, levels=(0.1, 0.3, 1.0, 3.0)):
    """间接法对初值的敏感性：在好初值（协态、乘子各分量）上加相对扰动；另试零协态（T 取被动支撑时间）与粗 LGR 初值。"""
    rng = np.random.default_rng(20261214)
    ok = lambda q: np.abs(pmp_residual(P, q)).max() < 1e-8 and abs(pmp_integrate(P, q).y[8, -1] - Jref) < 1e-8 * Jref
    out = {"levels": list(levels), "success": [], "trials": n_trial}
    for lv in levels:
        cnt = 0
        for _ in range(n_trial):
            q0 = prm_star.copy()
            q0[:4] *= 1 + lv * rng.uniform(-1, 1, 4)
            q0[5:] *= 1 + lv * rng.uniform(-1, 1, len(q0) - 5)
            q0[4] *= 1 + 0.1 * lv * rng.uniform(-1, 1)            # T 同时扰动（幅度取协态的十分之一）
            q, _, _ = solve_indirect(P, q0, maxfev=200, rtol=1e-10, atol=1e-11)
            cnt += bool(ok(q))
        out["success"].append(cnt)
    q0 = np.concatenate([np.zeros(4), [P.ts], np.zeros(len(prm_star) - 5)])
    q, _, _ = solve_indirect(P, q0, maxfev=200, rtol=1e-10, atol=1e-11)
    out["zero_guess_ok"] = bool(ok(q))
    q, _, _ = solve_indirect(P, prm_lgr, maxfev=200, rtol=1e-10, atol=1e-11)
    out["lgr6_guess_ok"] = bool(ok(q))
    out["lgr6_guess_err"] = float(np.abs(prm_lgr - prm_star).max() / np.abs(prm_star).max())
    return out


# ---------------------------------------------------------------- 主程序
def main():
    t_start = time.time()
    P = Problem()
    print(f"s = {P.s:.6f} m, z0 = {P.z0}, E0 = {P.E0:.4f} J, E* = {P.Es:.4f} J, 被动支撑 T = {P.ts:.5f} s", flush=True)
    res = dict(machine=machine_info(),
               setup=dict(dv=DV, y0=P.y0, vx0=P.vx0, E0=P.E0, E_star=P.Es, dE=P.Es - P.E0, dE_rel=(P.Es - P.E0) / P.Es,
                          vx_star=P.vxs, y_star=P.ys, s=P.s, s_star=P.nom["s"], z0=P.z0, T_passive=P.ts,
                          zlo_passive=P.zlo_passive, vx_lo_passive=P.zlo_passive[2], u_sat=U_SAT, M_rk4=M_RK4,
                          NS=NS, NP=NP, reps=REPS, ipopt_tol=IPOPT["ipopt"]["tol"], ode_rtol=TOL_ODE["rtol"],
                          ode_atol=TOL_ODE["atol"], n_guess=N_GUESS, N_show=N_SHOW))

    ref, sw, keep, prm, uref = solve_case(P, "主算例")
    res["ref"], res["main"] = ref, sw
    res["order"] = {m: order(sw[m]["N"], sw[m]["J_err"]) for m in ["ms", "trap", "hs"]}
    res["order_T"] = {m: order(sw[m]["N"], sw[m]["T_err"]) for m in ["ms", "trap", "hs"]}
    res["order_u"] = {m: order(sw[m]["N"], sw[m]["u_err"]) for m in ["ms", "trap", "hs"]}
    res["order_dE"] = {m: order(sw[m]["N"], sw[m]["dE"]) for m in ["ms", "trap", "hs"]}
    lg = sw["lgr"]
    res["lgr_first_below_1e-10"] = next((n for n, e in zip(lg["N"], lg["J_err"]) if e < 1e-10), None)
    tg = np.linspace(0, 1, 2001)
    ug = uref(tg)
    res["ref"]["u_peak"] = float(np.abs(ug).max())
    res["ref"]["u_min"], res["ref"]["u_max"] = float(ug.min()), float(ug.max())
    inner = (tg > 0.01) & (tg < 0.99)
    res["ref"]["tau_switch"] = float(tg[inner][np.argmax(np.diff(np.sign(ug[inner])) != 0)])  # u 由负变正（软→硬）
    s_ref, _ = indirect_solution(P, prm)
    Yr = s_ref.sol(tg)
    rr = np.hypot(Yr[0], Yr[1])
    res["ref"].update(r_max_inner=float(rr[inner].max()), vy_T=float(Yr[3, -1]), min_stiffness=float(1 + ug.min()),
                      compression_max=float(P.l0 - rr.min()), tau_rmin=float(tg[np.argmin(rr)]))
    Etot = P.energy(Yr[:4]) + 0.5 * P.k * (P.l0 - rr) ** 2               # 弹簧势能按标称刚度 k 计
    W = Etot - Etot[0]                                                   # 刚度调节做的净功
    res["ref"]["W_at_rmin"] = float(W[np.argmin(rr)])
    res["ref"]["W_end"] = float(W[-1])

    # 初值敏感性
    prm6 = costate_guess(P, keep["lgr", 6])
    res["sens"] = sensitivity(P, prm, prm6, ref["J"])
    print("初值敏感性", res["sens"], flush=True)

    # 与 s07 的联系：只补能量（不约束 vx）时，最优连续刚度 vs 伸展段常值 w
    PE = Problem(terminal=("r", "E"))
    dE_only = solve_lgr(PE, 24)
    pE = costate_guess(PE, dE_only)
    pE, rE, _ = solve_indirect(PE, pE)
    chkE = pmp_check(PE, pE)
    _, urefE = indirect_solution(PE, pE)
    s7 = s07_profile(P)
    res["s07cmp"] = dict(J_opt_E=chkE["J"], peak_opt_E=float(np.abs(urefE(tg)).max()), resid_E=float(np.abs(rE).max()),
                         w=s7["w"], J_s07=s7["J"], peak_s07=s7["w"], ratio_J=s7["J"] / chkE["J"],
                         ratio_peak=s7["w"] / float(np.abs(urefE(tg)).max()), vx_lo_s07=s7["vx_lo"],
                         t_bottom=s7["t_bottom"], t_lo=s7["t_lo"], J_ratio_full_vs_E=ref["J"] / chkE["J"])
    print("s07 对照", res["s07cmp"], flush=True)

    # 落脚量取周期解 s* 时（不随扰动调整）的同一问题：代价与峰值（只作说明）
    PS = Problem(s=P.nom["s"])
    dS = solve_lgr(PS, 24)
    tS = np.linspace(0, 1, 2001)
    res["s_star_case"] = dict(J=dS["J"], T=dS["T"], peak=float(np.abs(u_eval(dS["pieces"], tS)).max()),
                              J_ratio=dS["J"] / ref["J"], status=dS["status"])

    # 副算例：|u| <= U_SAT
    PB = Problem(umax=U_SAT)
    refB, swB, keepB, prmB, urefB = solve_case(PB, "饱和算例")
    ugB = urefB(tg)
    satm = np.abs(ugB) > U_SAT - 1e-9
    refB["sat_frac"] = float(satm.mean())
    refB["J_ratio"] = refB["J"] / ref["J"]
    res["sat"] = dict(ref=refB, **swB)
    res["sat_order"] = {m: order(swB[m]["N"], swB[m]["J_err"], ok=swB[m]["success"]) for m in METHODS}
    res["sat_order_u"] = {m: order(swB[m]["N"], swB[m]["u_err"], ok=swB[m]["success"]) for m in METHODS}
    res["sat_iters_ratio"] = {m: float(np.mean(np.array(swB[m]["iters"])[swB[m]["success"]]) / np.mean(sw[m]["iters"]))
                              for m in METHODS}
    res["sat_failed"] = {m: [N for N, ok in zip(swB[m]["N"], swB[m]["success"]) if not ok] for m in METHODS}
    res["sat_lgr_overshoot"] = float(max(swB["lgr"]["u_max"][-1], -swB["lgr"]["u_min"][-1]) - U_SAT)
    res["sat"]["sens"] = sensitivity(PB, prmB, costate_guess(PB, keepB["lgr", 6]), refB["J"])
    print("饱和算例初值敏感性", res["sat"]["sens"], flush=True)

    # 报告表格用的扁平键
    tab = {}
    for case, S in [("main", sw), ("sat", swB)]:
        for m in METHODS:
            for N in ([10, 18] if m == "lgr" else [10, 40]):
                i = S[m]["N"].index(N)
                tab[f"{case}_{m}{N}"] = {k: S[m][k][i] for k in S[m] if k not in ("status", "success")}
    res["tab"] = tab
    res["runtime_s"] = time.time() - t_start
    dump("method_compare", res)

    figures(P, PB, ref, refB, sw, swB, keep, keepB, uref, urefB, s7, U_SAT, urefE)
    print(f"完成，用时 {time.time() - t_start:.0f} s")


# ---------------------------------------------------------------- 图
def _ok(S, m, key):
    """只画 IPOPT 成功收敛的点。"""
    ok = np.asarray(S[m]["success"], bool)
    return np.asarray(S[m]["N"])[ok], np.maximum(np.asarray(S[m][key], float)[ok], 1e-16)


def _guides(ax, n0, e0, orders):
    """参考斜率线：f > 1 画在曲线上方、标注在线上方；f < 1 画在下方、标注在线下方。"""
    n = np.array([n0, 80.0])
    for q, ls, f in orders:
        y = f * e0 * (n / n0) ** -q
        ax.loglog(n, y, "k" + ls, lw=0.6)
        nm = np.sqrt(n0 * 80.0)
        ym = f * e0 * (nm / n0) ** -q
        ax.text(nm, ym * (2.2 if f > 1 else 1 / 2.2), rf"$N^{{-{q}}}$", fontsize=6.5, ha="center",
                va="bottom" if f > 1 else "top")


def figures(P, PB, ref, refB, sw, swB, keep, keepB, uref, urefB, s7, usat, urefE):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    tg = np.linspace(0, 1, 801)
    tt = np.linspace(0, 1, 1601)
    hand = lambda: [Line2D([], [], color=COL[m], marker=MARK[m], mfc="none", ms=3.5, lw=1.0, label=LABEL[m]) for m in METHODS]

    # (a) 各法最优控制与注入能量
    fig, axs = plt.subplots(1, 2, figsize=(TEXTW, 2.5))
    ax = axs[0]
    ax.plot(tg, uref(tg), "k-", lw=1.6)
    for m in METHODS:
        d = keep[m, N_SHOW]
        ax.plot(tt, u_eval(d["pieces"], tt), "-", color=COL[m], lw=0.8)
        tn, un = d["nodes"]
        ax.plot(tn, un, MARK[m], color=COL[m], ms=3.2, mfc="none", mew=0.8, ls="none")
    ax.plot(tg, urefE(tg), "--", color="0.55", lw=0.9)
    ax.plot(tg, np.where(tg * s7["t_lo"] >= s7["t_bottom"], s7["w"], 0.0), ":", color="0.35", lw=1.1)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel(r"$\tau=t/T$"); ax.set_ylabel(r"刚度调节 $u$")
    ax.set_title(f"(a) 最优控制（直接法 $N={N_SHOW}$）")
    hs = [Line2D([], [], color="k", lw=1.6, label=LABEL["ref"])] + hand() + \
         [Line2D([], [], color="0.55", ls="--", label="只约束能量的最优解"),
          Line2D([], [], color="0.35", ls=":", label="只在伸展段调刚度（常值）")]
    ax.legend(handles=hs, loc="upper left", fontsize=5.8)
    ax.set_xlim(0, 1); ax.set_ylim(-0.32, 0.72)
    # 右：沿参考解的注入能量 W(t) = E_tot(t) - E_tot(0)，E_tot 的弹簧势能按标称刚度 k 计
    s_ref, _ = indirect_solution(P, np.concatenate([ref["lam0"], [ref["T"]], ref["nu"]]))
    Y = s_ref.sol(tg)
    r = np.hypot(Y[0], Y[1])
    Etot = P.energy(Y[:4]) + 0.5 * P.k * (P.l0 - r) ** 2
    ax = axs[1]
    ax.plot(tg, Etot - Etot[0], "k-", lw=1.6, label=r"注入能量 $W$（参考解）")
    d = keep["lgr", N_SHOW]
    tn = np.linspace(0, 1, 41)
    Z = d["zfun"](tn)
    rr = np.hypot(Z[0], Z[1])
    ax.plot(tn, P.energy(Z) + 0.5 * P.k * (P.l0 - rr) ** 2 - Etot[0], MARK["lgr"], color=COL["lgr"], ms=2.6,
            mfc="none", mew=0.7, label=f"{LABEL['lgr']} $N={N_SHOW}$（状态多项式）")
    ax.axhline(P.Es - P.E0, color="k", ls=":", lw=0.7)
    ax2 = ax.twinx()
    ax2.plot(tg, (P.l0 - r) * 100, "-", color=C[5], lw=0.9)
    ax2.set_ylabel(r"腿压缩量 $l_0-r$ / cm", color=C[5])
    ax.plot([], [], "-", color=C[5], lw=0.9, label="腿压缩量（右轴）")
    ax.set_xlabel(r"$\tau=t/T$"); ax.set_ylabel(r"注入能量 $W$ / J")
    ax.set_title("(b) 注入能量与腿压缩量")
    ax.legend(loc="upper left", fontsize=5.8)
    top1 = 1.12 * max(float(np.max(Etot - Etot[0])), P.Es - P.E0)
    top2 = 1.12 * float(np.max((P.l0 - r) * 100))
    ax.set_xlim(0, 1); ax.set_ylim(-0.03 * top1, top1); ax2.set_ylim(-0.03 * top2, top2)
    fig.tight_layout()
    save(fig, "figE1_method_solutions")

    # (b) 误差随 N
    fig, axs = plt.subplots(1, 3, figsize=(TEXTW, 2.45))
    specs = [(axs[0], "J_err", "(a) 代价相对误差", r"$|J-J_{\rm ref}|/J_{\rm ref}$", [(2, "--", 3.0), (4, "-.", 0.25)]),
             (axs[1], "u_err", "(b) 控制误差", r"$\max_\tau|u-u_{\rm ref}|$", [(1, "--", 2.5), (2, "-.", 0.3)]),
             (axs[2], "dE", "(c) 重新积分后的终端能量误差", r"$|E(t_{\rm lo})-E^*|/E^*$", [(2, "--", 3.0), (4, "-.", 0.04)])]
    for ax, key, ttl, yl, gd in specs:
        for m in METHODS:
            ax.loglog(*_ok(sw, m, key), MARK[m] + "-", color=COL[m], ms=3.5, mfc="none")
        base = {"J_err": "trap", "u_err": "ms", "dE": "trap"}[key]
        _guides(ax, 10, sw[base][key][1], gd[:1])
        base2 = {"J_err": "hs", "u_err": "trap", "dE": "hs"}[key]
        _guides(ax, 10, sw[base2][key][1], gd[1:])
        ax.set_xlabel("区间数 / 配点数 $N$"); ax.set_ylabel(yl); ax.set_title(ttl)
        ax.set_xticks([5, 10, 20, 40, 80]); ax.set_xticklabels(["5", "10", "20", "40", "80"]); ax.set_xlim(4.3, 120)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * 12)                                   # 给上方的斜率标注留出位置
    fig.legend(handles=hand(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7)
    fig.tight_layout()
    save(fig, "figE2_convergence")

    # (c) Pareto：精度—计算时间
    fig, axs = plt.subplots(1, 2, figsize=(TEXTW * 0.86, 2.45))
    for ax, key, yl in [(axs[0], "J_err", r"$|J-J_{\rm ref}|/J_{\rm ref}$"), (axs[1], "dE", r"$|E(t_{\rm lo})-E^*|/E^*$")]:
        for m in METHODS:
            ax.loglog(sw[m]["time_ms"], np.maximum(sw[m][key], 1e-16), MARK[m] + "-", color=COL[m], ms=3.5, mfc="none")
        ax.axvline(ref["time_ms"], color="k", ls=":", lw=0.8)
        ax.set_xlabel("求解时间 / ms"); ax.set_ylabel(yl)
        ax.text(ref["time_ms"] * 0.9, 1e-12, "间接法\n（参考解）", fontsize=6.3, ha="right", va="bottom")
    axs[0].set_title("(a) 代价误差—求解时间"); axs[1].set_title("(b) 可实现性误差—求解时间")
    axs[1].legend(handles=hand(), loc="upper right", bbox_to_anchor=(0.86, 0.985), fontsize=6)
    fig.tight_layout()
    save(fig, "figE3_pareto")

    # (d) 饱和算例
    fig, axs = plt.subplots(1, 2, figsize=(TEXTW, 2.5))
    ax = axs[0]
    ax.plot(tg, uref(tg), "-", color="0.65", lw=1.0)
    ax.plot(tg, urefB(tg), "k-", lw=1.6)
    for m in METHODS:
        d = keepB[m, 20 if m != "lgr" else 18]
        ax.plot(tt, u_eval(d["pieces"], tt), "-", color=COL[m], lw=0.8)
    ax.axhline(usat, color="k", ls="--", lw=0.6); ax.axhline(-usat, color="k", ls="--", lw=0.6)
    ax.set_xlabel(r"$\tau=t/T$"); ax.set_ylabel(r"刚度调节 $u$"); ax.set_title(rf"(a) 加界 $|u|\leq {usat}$")
    hs = [Line2D([], [], color="0.65", lw=1.0, label="无界最优解"), Line2D([], [], color="k", lw=1.6, label=LABEL["ref"])] + \
         [Line2D([], [], color=COL[m], lw=0.8, label=LABEL[m] + (r" $N=18$" if m == "lgr" else r" $N=20$")) for m in METHODS]
    ax.legend(handles=hs, loc="lower right", fontsize=5.6); ax.set_xlim(0, 1); ax.set_ylim(-0.62, 0.52)
    ax = axs[1]
    for m in METHODS:
        ax.loglog(*_ok(swB, m, "J_err"), MARK[m] + "-", color=COL[m], ms=3.5, mfc="none")
        ax.loglog(*_ok(sw, m, "J_err"), ":", color=COL[m], lw=0.7)
    ax.set_xlabel("区间数 / 配点数 $N$"); ax.set_ylabel(r"$|J-J_{\rm ref}|/J_{\rm ref}$")
    ax.set_title("(b) 饱和后的收敛（点线：无界算例）")
    ax.set_xticks([5, 10, 20, 40, 80]); ax.set_xticklabels(["5", "10", "20", "40", "80"])
    ax.legend(handles=hand(), loc="lower left", fontsize=6)
    fig.tight_layout()
    save(fig, "figE4_saturation")


if __name__ == "__main__":
    main()
