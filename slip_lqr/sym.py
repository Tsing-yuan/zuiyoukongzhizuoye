"""第一级：SymPy 符号推导。生成推导页用的 LaTeX 片段，并把符号结果 lambdify 后与数值实现对照。"""
import json
import pathlib
import numpy as np
import sympy as sp

OUT = pathlib.Path(__file__).resolve().parents[2] / "results" / "data"


def derive():
    m, k, l0, g = sp.symbols("m k l_0 g", positive=True)
    xi, eta, u, v = sp.symbols("xi eta u v", real=True)
    y0, vx0, s = sp.symbols("y_0 v_{x0} s", real=True)
    r = sp.sqrt(xi ** 2 + eta ** 2)
    tex = {}

    # 1 支撑相：拉格朗日量 -> 运动方程
    L = sp.Rational(1, 2) * m * (u ** 2 + v ** 2) - m * g * eta - sp.Rational(1, 2) * k * (l0 - r) ** 2
    f = sp.Matrix([u, v, k * (l0 - r) * xi / (m * r), k * (l0 - r) * eta / (m * r) - g])
    z = sp.Matrix([xi, eta, u, v])
    Jf = sp.simplify(f.jacobian(z))
    E = sp.Rational(1, 2) * m * (u ** 2 + v ** 2) + m * g * eta + sp.Rational(1, 2) * k * (l0 - r) ** 2
    dE = sp.simplify((sp.Matrix([E]).jacobian(z) * f)[0])          # 应为 0
    tex["lagrangian"] = sp.latex(L)
    tex["stance_f"] = sp.latex(f)
    tex["stance_jac"] = sp.latex(Jf)
    tex["energy"] = sp.latex(E)
    tex["dE_dt"] = sp.latex(dE)

    # 2 触地映射 J1：顶点 (y0, vx0) 与前伸量 s -> 支撑初值
    eta_td = sp.sqrt(l0 ** 2 - s ** 2)
    v_td = -sp.sqrt(2 * g * (y0 - eta_td))
    z_td = sp.Matrix([-s, eta_td, vx0, v_td])
    J1 = sp.simplify(z_td.jacobian(sp.Matrix([y0, vx0, s])))
    tex["z_td"] = sp.latex(z_td)
    tex["J1"] = sp.latex(J1)

    # 3 离地事件：g(z) = r - l0，事件时间修正 / 投影
    gfun = r - l0
    grad_g = sp.Matrix([gfun]).jacobian(z)
    f_lo_at = f.subs(r, l0)            # r = l0 处弹簧力为零
    tex["grad_g"] = sp.latex(sp.simplify(grad_g))
    tex["g_dot_f"] = sp.latex(sp.simplify((grad_g * f)[0]))
    # 腾空向量场与支撑向量场在 r = l0 处的差（显著矩阵中的跳变项）
    f_flight = sp.Matrix([u, v, 0, -g])
    jump = sp.simplify((f - f_flight).subs(sp.sqrt(xi ** 2 + eta ** 2), l0))
    tex["field_jump"] = sp.latex(jump)

    # 4 离地 -> 顶点 J3
    y1 = eta + v ** 2 / (2 * g)
    J3 = sp.Matrix([y1, u]).jacobian(z)
    tex["J3"] = sp.latex(J3)

    # 5 等能量面降阶
    A11, A12, A21, A22, B1, B2, vs = sp.symbols("A_{11} A_{12} A_{21} A_{22} B_1 B_2 v^*")
    a_red = A22 - A21 * vs / g
    c_red = A21 / (m * g)
    tex["a_red"] = sp.latex(a_red)
    tex["c_red"] = sp.latex(c_red)

    # 6 离散 LQ：哈密顿函数、协态方程、驻值条件、横截条件 -> Riccati
    a, b, q, R, pf, lam1, x, uu, pk1 = sp.symbols("a b q r p_f lambda_{k+1} x_k u_k p_{k+1}")
    H = sp.Rational(1, 2) * (q * x ** 2 + R * uu ** 2) + lam1 * (a * x + b * uu)
    u_star = sp.solve(sp.diff(H, uu), uu)[0]
    costate = sp.diff(H, x)
    tex["H"] = sp.latex(H)
    tex["dH_du"] = sp.latex(sp.diff(H, uu))
    tex["u_star"] = sp.latex(u_star)
    tex["costate"] = sp.latex(costate)
    # 假设 lambda_k = p_k x_k，代入
    xk1 = a * x + b * u_star.subs(lam1, pk1 * sp.Symbol("x_{k+1}"))
    X1 = sp.Symbol("x_{k+1}")
    sol_x1 = sp.solve(sp.Eq(X1, a * x - b ** 2 / R * pk1 * X1), X1)[0]
    p_k = sp.simplify((q * x + a * pk1 * sol_x1) / x)
    tex["x_next"] = sp.latex(sol_x1)
    tex["riccati_rec"] = sp.latex(p_k)
    p_alt = q + a ** 2 * pk1 - a ** 2 * b ** 2 * pk1 ** 2 / (R + b ** 2 * pk1)
    tex["riccati_eq_check"] = sp.latex(sp.simplify(p_k - p_alt))
    K_k = sp.simplify(a * b * pk1 / (R + b ** 2 * pk1))
    tex["gain"] = sp.latex(K_k)
    # DARE 的二次式与正根
    P = sp.Symbol("p", positive=True)
    dare_poly = sp.expand(sp.numer(sp.together(q + a ** 2 * R * P / (R + b ** 2 * P) - P)))
    roots = sp.solve(dare_poly, P)
    tex["dare_poly"] = sp.latex(sp.collect(-dare_poly, P))
    tex["dare_roots"] = [sp.latex(rt) for rt in roots]
    # 闭环乘子
    tex["closed_loop"] = sp.latex(sp.simplify(a - b * K_k.subs(pk1, P)))

    # 7 分式线性映射矩阵（有限时域闭式解）
    Mm = sp.Matrix([[q * b ** 2 + a ** 2 * R, q * R], [b ** 2, R]])
    mu_ = sp.symbols("mu")
    tex["M"] = sp.latex(Mm)
    tex["M_charpoly"] = sp.latex(sp.factor(Mm.charpoly(mu_).as_expr()))
    tex["M_det"] = sp.latex(sp.factor(Mm.det()))

    # 8 N=2 步提升（零阶保持）
    N2a = a ** 2
    N2b = b * (1 + a)
    tex["lift2"] = sp.latex(sp.Matrix([N2a, N2b]))

    # 9 摩擦锥：|Fx|/Fy = |xi|/eta = |tan phi|
    F = k * (l0 - r)
    ratio = sp.simplify((F * xi / r) / (F * eta / r))
    tex["fric_ratio"] = sp.latex(ratio)

    funcs = {
        "J1": sp.lambdify((y0, vx0, s, l0, g), J1, "numpy"),
        "Jf": sp.lambdify((xi, eta, u, v, m, k, l0, g), Jf, "numpy"),
        "dare": sp.lambdify((a, b, q, R), roots, "numpy"),
    }
    return tex, funcs, dE


def check_against_numeric():
    """符号结果 lambdify 后与 model.py 中的手写解析式逐元素比较。"""
    from .model import Params, touchdown_state, stance_jac
    from .lqr import dare_scalar_closed
    p = Params()
    tex, F, dE = derive()
    out = {"dE_dt_simplified": str(dE)}
    z_td, J1n = touchdown_state(0.58, 2.0, 0.153, p)
    J1s = np.array(F["J1"](0.58, 2.0, 0.153, p.l0, p.g), float)
    out["J1_maxdiff"] = float(np.abs(J1s - J1n).max())
    zz = np.array([-0.08, 0.46, 1.9, -0.4])
    Jfs = np.array(F["Jf"](*zz, p.m, p.k, p.l0, p.g), float)
    out["Jf_maxdiff"] = float(np.abs(Jfs - stance_jac(zz, p)).max())
    roots = np.array(F["dare"](1.888, -6.167, 10.0, 1.0), float)
    pc, _ = dare_scalar_closed(1.888, -6.167, 10.0, 1.0)
    out["dare_root_sym"] = roots.tolist()
    out["dare_root_closed"] = pc
    return tex, out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tex, out = check_against_numeric()
    # write_bytes：各平台都写 LF 换行
    (OUT / "sym_tex.json").write_bytes(json.dumps(tex, ensure_ascii=False, indent=1).encode("utf-8"))
    (OUT / "sym_check.json").write_bytes(json.dumps(out, ensure_ascii=False, indent=1).encode("utf-8"))
    print(json.dumps(out, indent=1))
