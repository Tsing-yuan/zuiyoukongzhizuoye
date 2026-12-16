"""标称周期轨道、降阶线性模型与非线性闭环仿真。"""
import numpy as np
from scipy.optimize import brentq
from .model import Params, Fall, apex_map, energy_apex, y_on_level, grf, stance_rhs
from .lqr import dare_scalar_closed, dare_iterate

VX_REF = 2.0      # 参考水平速度 [m/s]
Y_REF = 0.58      # 参考顶点高度 [m]


def find_fixed_point(p, vx=VX_REF, y=Y_REF, bracket=None, **kw):
    """在给定顶点 (y, vx) 下求对称周期步态的落脚前伸量 s*：P(y, vx; s*)_vx = vx。"""
    f = lambda s: apex_map(y, vx, s, p, **kw)[0][1] - vx
    if bracket is None:
        grid = np.linspace(0.05 * p.l0, 0.6 * p.l0, 80)
        vals = []
        for s in grid:
            try:
                vals.append(f(s))
            except Fall:
                vals.append(np.nan)
        vals = np.array(vals)
        # 取前伸量最小的那个符号变化（对称步态，离地角 = 触地角）
        idx = [i for i in range(len(grid) - 1)
               if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] < 0]
        bracket = (grid[idx[0]], grid[idx[0] + 1])
    return brentq(f, *bracket, xtol=1e-15, rtol=1e-15)


def nominal(p=None, vx=VX_REF, y=Y_REF, **kw):
    p = p or Params()
    s = find_fixed_point(p, vx, y, **kw)
    x1, A, B, info = apex_map(y, vx, s, p, jac=True, dense=True, **kw)
    a = A[1, 1] - A[1, 0] * vx / p.g             # 等能量面上的速度乘子
    c = A[1, 0] / (p.m * p.g)                    # 能量偏差耦合
    b = B[1, 0]
    gy, gv, gs = info["dtheta_lo"]
    return dict(p=p, vx=vx, y=y, s=s, E=energy_apex(y, vx, p), A=A, B=B, a=a, b=b, c=c,
                th_td=info["theta_td"], th_lo=info["theta_lo"], T=info["T"],
                t_stance=info["t_stance"], t_flight=info["t_flight_down"] + info["t_flight_up"],
                resid=x1 - np.array([y, vx]), info=info,
                # 离地角线性化（降阶坐标）：d theta_lo = Lv dv + LE dE + Ls ds
                Lv=gv - gy * vx / p.g, LE=gy / (p.m * p.g), Ls=gs)


def stance_profile(info, p, n=400):
    """支撑相内的地面反力与摩擦比 |Fx|/Fy。"""
    sol = info["sol"]
    ts = info["t_stance"]
    t = np.linspace(0, ts, n)
    Z = sol.sol(t)[:4]
    Fx, Fy = grf(Z, p)
    return t, Fx, Fy, Z


def step(y, vx, s, p, dense=False):
    x1, info = apex_map(y, vx, s, p, dense=dense)
    out = dict(y=x1[0], vx=x1[1], th_td=info["theta_td"], th_lo=info["theta_lo"],
               T=info["T"], info=info)
    if dense:
        t, Fx, Fy, _ = stance_profile(info, p, n=200)
        m = Fy > 1e-9 * p.m * p.g
        out["fric_max"] = np.max(np.abs(Fx[m]) / Fy[m])
        out["Fy_min"] = Fy.min()
    return out


def lqr_policy(nom, q, r, sat=False, ff=True):
    """u = s* - K dv - K_E dE；K_E = c/b 使能量偏差下的稳态速度误差为零（一阶）。"""
    _, K = dare_scalar_closed(nom["a"], nom["b"], q, r)
    KE = nom["c"] / nom["b"] if ff else 0.0
    p = nom["p"]

    def pol(k, y, vx, E):
        ds = -K * (vx - nom["vx"]) - KE * (E - nom["E"])
        s = nom["s"] + ds
        if sat:
            s = np.clip(s, -p.s_max, p.s_max)
        return s
    pol.K, pol.KE = K, KE
    return pol


def lqi_gains(a, b, q, qz, r):
    """等能量面标量模型加离散积分器 z+ = z + dv 的增广 DARE（手写 Riccati 迭代）。
    增广状态 (dv, z)：A = [[a, 0], [1, 1]]，B = [b, 0]^T，Q = diag(q, qz)；返回 K = (K_v, K_z)、P 与闭环特征值。"""
    A = np.array([[a, 0.0], [1.0, 1.0]])
    B = np.array([[b], [0.0]])
    P, K, _ = dare_iterate(A, B, np.diag([q, qz]), np.array([[r]]))
    return K.ravel(), P, np.linalg.eigvals(A - B @ K)


def lqi_policy(nom, q, r, qz, ff=True):
    """LQI：u = s* - K_v dv - K_z z - K_E dE，z 为此前各顶点速度偏差之和。
    模型失配在每步顶点速度上留下的恒值偏差，静态 LQR 只能压小、积分项可以消掉。每次闭环仿真前须新建（z 从零开始）。"""
    K, _, _ = lqi_gains(nom["a"], nom["b"], q, qz, r)
    KE = nom["c"] / nom["b"] if ff else 0.0
    state = {"z": 0.0}

    def pol(k, y, vx, E):
        dv = vx - nom["vx"]
        s = nom["s"] - K[0] * dv - K[1] * state["z"] - KE * (E - nom["E"])
        state["z"] += dv
        return s
    pol.K, pol.KE, pol.state = K, KE, state
    return pol


def simulate(policy, y0, vx0, n, p, push=None, dense=True):
    """非线性闭环仿真 n 步。push: {k: dvx} 表示第 k 个顶点处施加水平速度冲击。"""
    rec = {k: [] for k in ["y", "vx", "E", "s", "th_td", "th_lo", "T", "fric", "Fy_min"]}
    y, vx = y0, vx0
    fell = None
    for k in range(n):
        if push and k in push:
            vx += push[k]
        E = energy_apex(y, vx, p)
        s = policy(k, y, vx, E)
        rec["y"].append(y); rec["vx"].append(vx); rec["E"].append(E); rec["s"].append(s)
        try:
            o = step(y, vx, s, p, dense=dense)
        except Fall as e:
            fell = (k, str(e))
            break
        rec["th_td"].append(o["th_td"]); rec["th_lo"].append(o["th_lo"]); rec["T"].append(o["T"])
        rec["fric"].append(o.get("fric_max", np.nan)); rec["Fy_min"].append(o.get("Fy_min", np.nan))
        y, vx = o["y"], o["vx"]
    else:
        rec["y"].append(y); rec["vx"].append(vx); rec["E"].append(energy_apex(y, vx, p))
    out = {k: np.array(v) for k, v in rec.items()}
    out["fell"] = fell
    return out


def reduced_map(vx, s, E, p, jac=False):
    """等能量面上的一维非线性返回映射 vx_{k+1} = F_E(vx_k, s_k)。"""
    y = y_on_level(E, vx, p)
    if not jac:
        x1, _ = apex_map(y, vx, s, p)
        return x1[1]
    x1, A, B, _ = apex_map(y, vx, s, p, jac=True)
    return x1[1], A[1, 1] - A[1, 0] * vx / p.g, B[1, 0]


def s_star_table(nom, rel=0.2, n=41):
    """不同能量水平下（顶点速度保持 vx*）的周期步态落脚量 s*(E)，用于非线性前馈（增益调度）。"""
    p = nom["p"]
    Es = nom["E"] * (1 + np.linspace(-rel, rel, n))
    ss = []
    for E in Es:
        y = y_on_level(E, nom["vx"], p)
        try:
            ss.append(find_fixed_point(p, nom["vx"], y, bracket=(nom["s"] - 0.03, nom["s"] + 0.03)))
        except (Fall, ValueError):
            ss.append(np.nan)
    ss = np.array(ss)
    ok = np.isfinite(ss)
    return Es[ok], ss[ok]


def lqr_policy_sched(nom, q, r, table=None, sat=False):
    """u = s*(E) - K (vx - vx*)：能量偏差下用精确的周期落脚量代替一阶前馈。sat=True 时按触地摩擦锥截断。"""
    _, K = dare_scalar_closed(nom["a"], nom["b"], q, r)
    Es, ss = table if table is not None else s_star_table(nom)
    p = nom["p"]

    def pol(k, y, vx, E):
        s = np.interp(E, Es, ss) - K * (vx - nom["vx"])
        return np.clip(s, -p.s_max, p.s_max) if sat else s
    pol.K = K
    return pol


def design_weights(nom, q=10.0, r_alpha=1.0):
    """与主线一致的权重：速度偏差 q = 10，着地角 r = 1 rad^-2；换算到前伸量 s = l0 sin(alpha) 上。"""
    p = nom["p"]
    ds_dalpha = p.l0 * np.cos(np.arcsin(nom["s"] / p.l0))
    return q, r_alpha / ds_dalpha ** 2


def bryson_weights(nom, dv_max=0.10):
    """Bryson 规则：q = 1/dv_max^2，r = 1/(s_max - s*)^2（摩擦锥给落脚点留下的裕度）。"""
    p = nom["p"]
    return 1.0 / dv_max ** 2, 1.0 / (p.s_max - nom["s"]) ** 2


def sched_table(nom, rel=0.3, n=61):
    """增益调度表：各能量水平（顶点速度 vx*）上的周期落脚量与局部线性模型。"""
    p = nom["p"]
    keys = ["E", "s", "a", "b", "th_lo", "Lv", "Ls", "y"]
    tab = {k: [] for k in keys}
    for E in nom["E"] * (1 + np.linspace(-rel, rel, n)):
        y = y_on_level(E, nom["vx"], p)
        try:
            nE = nominal(p, nom["vx"], y)
        except (Fall, ValueError, IndexError):
            continue
        for k in keys:
            tab[k].append(E if k == "E" else nE[k])
    return {k: np.array(v) for k, v in tab.items()}


def lqr_policy_gs(nom, q, r, tab, sat=False):
    """增益调度 LQR：s = s*(E) - K(E) (vx - vx*)，K(E) 由局部 (a(E), b(E)) 的 DARE 给出。"""
    p = nom["p"]
    Ks = np.array([dare_scalar_closed(a, b, q, r)[1] for a, b in zip(tab["a"], tab["b"])])

    def pol(k, y, vx, E):
        s = np.interp(E, tab["E"], tab["s"]) - np.interp(E, tab["E"], Ks) * (vx - nom["vx"])
        return np.clip(s, -p.s_max, p.s_max) if sat else s
    pol.Ks = Ks
    return pol
