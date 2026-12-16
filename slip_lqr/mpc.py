"""约束 LQR / MPC（CasADi + qpOASES）。预测模型为当前能量水平上的局部降阶模型（参数随能量调度）：
    x_{k+1} = a(E) x_k + b(E) u_k，u = s - s*(E)，
约束：触地摩擦锥 |s*(E) + u| <= s_max；离地摩擦锥 |theta_lo*(E) + Lv x + Ls u| <= atan(mu) - backoff。
终端代价取局部 DARE 解 P(E)。"""
import numpy as np
import casadi as ca
from .lqr import dare_scalar_closed


class MPC:
    def __init__(self, nom, q, r, Np=10, backoff_deg=1.0, use_lo=True, use_td=True, terminal="dare", prestab=True):
        """prestab=True：预稳定预测 u_k = -K x_k + v_k，以 v 为决策变量。开环 a > 1 时直接以 u 为变量的凝聚 QP
        含 a^Np 量级的系数（Np = 30 时约 1.6e7），qpOASES 解出现厘米级误差。"""
        self.nom, self.Np, self.q, self.r, self.terminal = nom, Np, q, r, terminal
        p = nom["p"]
        opti = ca.Opti("conic")
        U = opti.variable(Np)
        P = {k: opti.parameter() for k in ["x0", "a", "b", "s", "th", "Lv", "Ls", "Pf", "th0", "g0", "sj", "K"]}
        X = [P["x0"]]
        V = U
        Us = []
        J = 0
        th_max = np.arctan(p.mu) - np.radians(backoff_deg)
        for k in range(Np):
            Uk = (-P["K"] * X[k] + V[k]) if prestab else V[k]
            Us.append(Uk)
            J += q * X[k] ** 2 + r * Uk ** 2
            if use_td:
                opti.subject_to(opti.bounded(-p.s_max, P["s"] + Uk, p.s_max))
            if use_lo and k == 0:      # 第一步：离地角在 (当前状态, s_j) 处的线性化（SQP 时由真实映射给出）
                opti.subject_to(opti.bounded(-th_max, P["th0"] + P["g0"] * (P["s"] + Uk - P["sj"]), th_max))
            elif use_lo:
                opti.subject_to(opti.bounded(-th_max, P["th"] + P["Lv"] * X[k] + P["Ls"] * Uk, th_max))
            X.append(P["a"] * X[k] + P["b"] * Uk)
        J += P["Pf"] * X[Np] ** 2
        opti.minimize(J)
        opti.solver("qpoases", {"printLevel": "none", "error_on_fail": False})
        self.opti, self.V, self.Uexpr, self.P = opti, V, ca.vertcat(*Us), P
        self.table = None
        self.feasible = []

    def local(self, E):
        nom, tab = self.nom, self.table
        if tab is None:
            return dict(a=nom["a"], b=nom["b"], s=nom["s"], th=nom["th_lo"], Lv=nom["Lv"], Ls=nom["Ls"])
        f = lambda k: float(np.interp(E, tab["E"], tab[k]))
        return dict(a=f("a"), b=f("b"), s=f("s"), th=f("th_lo"), Lv=f("Lv"), Ls=f("Ls"))

    def solve(self, x, E=None, lin0=None):
        """lin0 = (th0, g0, sj)：第一步离地角在 s = sj 处的值与对 s 的导数；缺省时用调度表的线性模型。"""
        loc = self.local(self.nom["E"] if E is None else E)
        Pd, Kd = dare_scalar_closed(loc["a"], loc["b"], self.q, self.r)
        Pf = Pd if self.terminal == "dare" else self.q
        if lin0 is None:
            lin0 = (loc["th"] + loc["Lv"] * x, loc["Ls"], loc["s"])
        for k, v in dict(loc, x0=x, Pf=Pf, th0=lin0[0], g0=lin0[1], sj=lin0[2], K=Kd).items():
            self.opti.set_value(self.P[k], v)
        try:
            sol = self.opti.solve()
            u = np.array(sol.value(self.Uexpr)).ravel()
            ok = sol.stats()["success"]
        except RuntimeError:
            u = np.array(self.opti.debug.value(self.Uexpr)).ravel(); ok = False
        self.feasible.append(ok)
        return u, loc

    def policy(self, sqp=False, iters=6):
        """sqp=True：在真实状态处用变分法求离地角及其对 s 的导数，重新线性化第一步约束并迭代（顺序二次规划）。"""
        nom = self.nom
        from .model import apex_map, Fall

        def pol(k, y, vx, E):
            u, loc = self.solve(vx - nom["vx"], E)
            s = loc["s"] + u[0]
            if not sqp:
                return s
            for _ in range(iters):
                try:
                    _, _, _, inf = apex_map(y, vx, s, nom["p"], jac=True)
                except Fall:
                    break
                lin0 = (inf["theta_lo"], inf["dtheta_lo"][2], s)
                u, loc = self.solve(vx - nom["vx"], E, lin0)
                s_new = loc["s"] + u[0]
                if abs(s_new - s) < 1e-7:
                    s = s_new
                    break
                s = s_new
            return s
        return pol
