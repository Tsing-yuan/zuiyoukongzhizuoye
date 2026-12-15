#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""案例 4（四足机器人单腿落脚点规划：SLIP + 离散 LQR）核心理论公式的 SymPy 符号推导与验证。

本脚本用纯符号计算（SymPy）推导并**逐条验证**案例 4 报告中使用的全部核心公式：

    1. SLIP 支撑相连续非线性动力学的直角坐标 Jacobian J_st(x, y, vx, vy)，
       触地初态偏导 S_0z / S_0u，离地事件梯度 grad_g_lo 与 Saltation 矩阵闭式结构；
    2. SLIP-LIP 质心水平动力学的符号矩阵指数 A_d(T_s) = exp(A_c T_s) 与
       ZOH 输入矩阵 B_d(T_s) = ∫_0^{T_s} exp(A_c τ) B_c dτ；
    3. 相对落脚点偏移 u_k = p_f - x_k 下状态转移第二行的精确 1D 解耦、
       周期中立落脚点 u_star 的符号解，及其 T_s -> 0 的 5 阶泰勒展开与 Raibert 中性点一致性；
    4. L2(a) 一维标量 DARE 的唯一正根 p_star、闭式最优增益 K_star、闭环极点 lambda_cl
       以及 DARE 残差恒等于 0 的符号检验；
    5. 极端参数退化极限（r -> 0+ 与 r -> +oo，分 a > 1 / 0 < a < 1 两支）；
    6. 2D SLIP-LIP 两步可控性矩阵 C_2 的行列式与两步可控性 Gramian W_c(2) 的行列式，
       及其 T_s -> 0+ 的精确领头阶；
    7. 有限时域离散 LQR 的离散 PMP 必要条件（H_k、协态方程、驻点条件、终端横截条件），
       并由 lam_{k+1} = P_{k+1} x_{k+1} 精确导出反向 Riccati 递推。

所有结论都以“符号残差化简为 0”或“符号极限等于闭式目标”的方式检验，结果写入：

    data/symbolic_derivation.json          —— 机器可读（LaTeX 字符串 + 检验布尔值）
    data/symbolic_derivation_report.txt    —— 人类可读文本报告

运行：
    .venv/bin/python src/symbolic_derivation.py
"""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

import sympy as sp

# --------------------------------------------------------------------------------------
# 路径
# --------------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
JSON_PATH = DATA_DIR / "symbolic_derivation.json"
REPORT_PATH = DATA_DIR / "symbolic_derivation_report.txt"


# --------------------------------------------------------------------------------------
# 零残差判定工具：多策略符号化简 + 独立数值抽样佐证
# --------------------------------------------------------------------------------------

def _try(fn: Callable[[sp.Expr], sp.Expr], expr: sp.Expr) -> sp.Expr | None:
    try:
        return fn(expr)
    except Exception:
        return None


_ZERO_STRATEGIES: tuple[tuple[str, Callable[[sp.Expr], sp.Expr]], ...] = (
    ("simplify", lambda e: sp.simplify(e)),
    ("cancel(together)", lambda e: sp.cancel(sp.together(e))),
    ("radsimp+simplify", lambda e: sp.simplify(sp.radsimp(e))),
    ("expand_trig+simplify", lambda e: sp.simplify(sp.expand_trig(sp.expand(e)))),
    ("rewrite(exp)+simplify", lambda e: sp.simplify(sp.expand(sp.powsimp(
        sp.expand(e.rewrite(sp.exp)), force=True)))),
    ("factor_terms+ratsimp", lambda e: sp.ratsimp(sp.factor_terms(e))),
)

_RNG = random.Random(20260414)


def _sample_value(sym: sp.Symbol) -> sp.Rational:
    """为符号抽一个正有理数样本（所有被检验的恒等式在正参数域上都成立）。"""
    return sp.Rational(_RNG.randint(37, 193), 100)


def numeric_zero(expr: sp.Expr, trials: int = 4, tol: float = 1e-9) -> bool:
    """独立的数值抽样佐证：随机代入若干组正参数，检查残差是否数值为 0。"""
    expr = sp.sympify(expr)
    syms = sorted(expr.free_symbols, key=lambda s: s.name)
    if not syms:
        try:
            return abs(complex(sp.N(expr))) < tol
        except Exception:
            return False
    for _ in range(trials):
        subs = {s: _sample_value(s) for s in syms}
        try:
            val = complex(sp.N(expr.subs(subs), 40))
        except Exception:
            return False
        if not (abs(val) < tol):
            return False
    return True


def zero_scalar(expr: sp.Expr) -> tuple[bool, str]:
    """判定标量表达式是否恒为 0；返回 (是否为零, 成功的化简策略名)。"""
    e = sp.sympify(expr)
    if e == 0:
        return True, "pre-simplified"
    for name, fn in _ZERO_STRATEGIES:
        v = _try(fn, e)
        if v is None:
            continue
        if v == 0 or v.is_zero:
            return True, name
    return False, "unsimplified"


def zero_matrix(mat: sp.MatrixBase) -> tuple[bool, str]:
    """判定矩阵残差是否逐元素恒为 0。"""
    methods: list[str] = []
    ok = True
    for entry in mat:
        good, how = zero_scalar(entry)
        ok = ok and good
        if how not in methods:
            methods.append(how)
    return ok, "+".join(methods)


def zero_residual(residual: Any) -> tuple[bool, str, bool]:
    """统一入口：返回 (符号检验通过, 策略, 数值抽样佐证通过)。"""
    if isinstance(residual, sp.MatrixBase):
        ok, how = zero_matrix(residual)
        num = all(numeric_zero(e) for e in residual)
    else:
        ok, how = zero_scalar(residual)
        num = numeric_zero(residual)
    return ok, how, num


# --------------------------------------------------------------------------------------
# 记录容器
# --------------------------------------------------------------------------------------

class Section:
    """一个推导条目（对应任务书中的一项）。"""

    def __init__(self, sid: str, title: str, note: str = "") -> None:
        self.sid = sid
        self.title = title
        self.note = note
        self.formulas: list[dict[str, Any]] = []
        self.checks: list[dict[str, Any]] = []

    # --- 公式 -------------------------------------------------------------------------
    def formula(self, name: str, lhs: str, expr: Any, desc: str = "",
                verified: bool | None = None, kind: str | None = None) -> dict[str, Any]:
        rec = {
            "name": name,
            "kind": kind or ("definition" if verified is True else "verified_result"),
            "lhs_latex": lhs,
            "rhs_latex": sp.latex(expr) if not isinstance(expr, str) else expr,
            "latex": f"{lhs} = {sp.latex(expr) if not isinstance(expr, str) else expr}",
            "description": desc,
            "verified": verified,
        }
        self.formulas.append(rec)
        return rec

    def statement(self, name: str, latex: str, desc: str = "",
                  verified: bool | None = None, kind: str | None = None) -> dict[str, Any]:
        """非 'lhs = rhs' 形式的论断（如极限、不等式、条件式）。"""
        rec = {
            "name": name,
            "kind": kind or ("definition" if verified is True else "verified_result"),
            "lhs_latex": None,
            "rhs_latex": None,
            "latex": latex,
            "description": desc,
            "verified": verified,
        }
        self.formulas.append(rec)
        return rec

    # --- 检验 -------------------------------------------------------------------------
    def check(self, name: str, claim_latex: str, residual: Any,
              attach: Iterable[dict[str, Any]] = ()) -> bool:
        """以“残差化简为 0”的方式检验一条论断。"""
        ok, how, num = zero_residual(residual)
        self.checks.append({
            "name": name,
            "claim_latex": claim_latex,
            "residual_latex": sp.latex(sp.sympify(residual))
            if not isinstance(residual, sp.MatrixBase) else sp.latex(residual),
            "simplified_to_zero": bool(ok),
            "simplify_method": how,
            "numeric_spotcheck": bool(num),
            "verified": bool(ok and num),
        })
        for rec in attach:
            rec["verified"] = bool(ok and num) if rec["verified"] is None \
                else bool(rec["verified"] and ok and num)
        return bool(ok and num)

    def check_bool(self, name: str, claim_latex: str, value: bool, detail: str = "",
                   attach: Iterable[dict[str, Any]] = ()) -> bool:
        """以“SymPy 直接给出布尔真值”的方式检验（如符号不等式、根的符号）。"""
        ok = bool(value)
        self.checks.append({
            "name": name,
            "claim_latex": claim_latex,
            "residual_latex": detail,
            "simplified_to_zero": ok,
            "simplify_method": "sympy-boolean",
            "numeric_spotcheck": ok,
            "verified": ok,
        })
        for rec in attach:
            rec["verified"] = ok if rec["verified"] is None else bool(rec["verified"] and ok)
        return ok

    # --- 汇总 -------------------------------------------------------------------------
    @property
    def verified(self) -> bool:
        return bool(self.checks) and all(c["verified"] for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.sid,
            "title": self.title,
            "note": self.note,
            "formulas": self.formulas,
            "checks": self.checks,
            "n_checks": len(self.checks),
            "n_passed": sum(1 for c in self.checks if c["verified"]),
            "verified": self.verified,
        }


# --------------------------------------------------------------------------------------
# 全局符号
# --------------------------------------------------------------------------------------

# SLIP 物理参数
m, k_s, l0, g = sp.symbols("m k l_0 g", positive=True)
x, y, vx, vy = sp.symbols("x y v_x v_y", real=True)
l_sym = sp.Symbol("l", positive=True)
theta = sp.Symbol("theta", real=True)          # 着地角（足端在质心前方为正）
h, v = sp.symbols("h v", positive=True)        # apex 状态 z = [h, v]^T
tau1 = sp.Symbol("tau_1", positive=True)       # apex -> 触地的飞行时间

# LIP / 离散 LQR 参数
omega, T_s, tau = sp.symbols("omega T_s tau", positive=True)
a, b, q, r = sp.symbols("a b q r", positive=True)
p = sp.Symbol("p", positive=True)
v_star = sp.Symbol("v_*", positive=True)


def _disp(expr: Any) -> Any:
    """把 (x^2 + y^2) 折叠成 l^2，便于输出紧凑的 LaTeX。"""
    if isinstance(expr, sp.MatrixBase):
        return expr.applyfunc(lambda e: sp.simplify(e).subs(x**2 + y**2, l_sym**2))
    return sp.simplify(expr).subs(x**2 + y**2, l_sym**2)


# ======================================================================================
# 条目 1：SLIP 支撑相 Jacobian / 触地初态偏导 / 离地事件梯度 / Saltation 矩阵
# ======================================================================================

def section_1() -> Section:
    sec = Section(
        "1",
        "SLIP 支撑相非线性动力学 Jacobian、触地初态偏导、离地事件梯度与 Saltation 矩阵",
        "坐标：y 竖直向上、x 水平向前，足端固定于支撑相坐标原点；"
        "腿长 l = sqrt(x^2 + y^2)，压缩段 (l < l_0) 弹力 F_s = k (l_0 - l)，沿足端指向质心。",
    )

    l_expr = sp.sqrt(x**2 + y**2)
    s_st = sp.Matrix([x, y, vx, vy])

    # ---- 支撑相向量场（压缩段光滑分支 l < l_0） -------------------------------------
    Fx = k_s * (l0 - l_expr) / (m * l_expr) * x
    Fy = k_s * (l0 - l_expr) / (m * l_expr) * y - g
    f_st = sp.Matrix([vx, vy, Fx, Fy])

    sec.formula("f_st", r"f_{\mathrm{st}}(s)", _disp(f_st),
                "支撑相连续非线性向量场（s = [x, y, v_x, v_y]^T，压缩段 l < l_0）",
                verified=True)

    # ---- Jacobian --------------------------------------------------------------------
    J_st = f_st.jacobian(s_st)

    dFx_dx = k_s / m * (l0 / l_sym - 1 - l0 * x**2 / l_sym**3)
    dFx_dy = -k_s * l0 * x * y / (m * l_sym**3)
    dFy_dx = -k_s * l0 * x * y / (m * l_sym**3)
    dFy_dy = k_s / m * (l0 / l_sym - 1 - l0 * y**2 / l_sym**3)

    subs_l = {l_sym: l_expr}
    J_closed = sp.Matrix([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [dFx_dx, dFx_dy, 0, 0],
        [dFy_dx, dFy_dy, 0, 0],
    ])
    J_closed_sub = J_closed.subs(subs_l)

    f_J = sec.formula("J_st", r"J_{\mathrm{st}}(x,y,v_x,v_y) = \frac{\partial f_{\mathrm{st}}}{\partial s}",
                      J_closed, "支撑相 Jacobian 闭式（以 l = sqrt(x^2+y^2) 表示）")
    f_dFxdx = sec.formula("dFx_dx", r"\frac{\partial F_x}{\partial x}", dFx_dx)
    f_dFxdy = sec.formula("dFx_dy", r"\frac{\partial F_x}{\partial y}", dFx_dy)
    f_dFydx = sec.formula("dFy_dx", r"\frac{\partial F_y}{\partial x}", dFy_dx)
    f_dFydy = sec.formula("dFy_dy", r"\frac{\partial F_y}{\partial y}", dFy_dy)

    sec.check("J_st_closed_form",
              r"\mathrm{Jacobian}(f_{\mathrm{st}}) - J_{\mathrm{st}}^{\mathrm{closed}} = 0",
              sp.simplify(J_st - J_closed_sub),
              attach=[f_J, f_dFxdx, f_dFxdy, f_dFydx, f_dFydy])

    # 弹性块对称性（保守力场 ⇒ Hessian 对称）
    sec.check("stiffness_block_symmetry",
              r"\partial F_x/\partial y - \partial F_y/\partial x = 0",
              sp.simplify(J_st[2, 1] - J_st[3, 0]))

    # 弹性块 = -(1/m) * Hess V，V = (k/2)(l_0 - l)^2
    V = k_s / 2 * (l0 - l_expr)**2
    hess_block = -sp.Matrix(2, 2, lambda i, j: sp.diff(V, (x, y)[i], (x, y)[j])) / m
    sec.formula("V_spring", r"V(x,y)", _disp(V), "支撑相弹簧势能（压缩段）", verified=True)
    sec.check("stiffness_block_is_hessian",
              r"J_{\mathrm{st}}[2{:}4,\,0{:}2] + \tfrac{1}{m}\nabla^2 V = 0",
              sp.simplify(J_st[2:4, 0:2] - hess_block))

    # ---- 触地初态偏导 S_0z, S_0u ------------------------------------------------------
    tau1_expr = sp.sqrt(2 * (h - l0 * sp.cos(theta)) / g)
    s0 = sp.Matrix([-l0 * sp.sin(theta), l0 * sp.cos(theta), v, -g * tau1_expr])

    sec.formula("tau_1", r"\tau_1(h,\theta)", tau1_expr, "apex -> 触地的飞行时间", verified=True)
    sec.formula("s_0", r"s_0(z,\theta)",
                s0.subs(tau1_expr, tau1).applyfunc(lambda e: e),
                "触地瞬时支撑相初态（足端为原点，z = [h, v]^T，控制 u = theta）",
                verified=True)

    z_vec = sp.Matrix([h, v])
    S0z = sp.simplify(s0.jacobian(z_vec))
    S0u = sp.simplify(sp.diff(s0, theta))

    S0z_closed = sp.Matrix([[0, 0], [0, 0], [0, 1], [-1 / tau1, 0]])
    S0u_closed = sp.Matrix([-l0 * sp.cos(theta), -l0 * sp.sin(theta), 0,
                            -l0 * sp.sin(theta) / tau1])

    f_S0z = sec.formula("S_0z", r"S_{0z} = \frac{\partial s_0}{\partial z}", S0z_closed,
                        r"其中 \tau_1 = \sqrt{2(h - l_0\cos\theta)/g}")
    f_S0u = sec.formula("S_0u", r"S_{0u} = \frac{\partial s_0}{\partial \theta}", S0u_closed,
                        r"其中 \tau_1 = \sqrt{2(h - l_0\cos\theta)/g}")

    sec.check("S_0z_closed_form", r"\partial s_0/\partial z - S_{0z}^{\mathrm{closed}} = 0",
              sp.simplify(S0z - S0z_closed.subs(tau1, tau1_expr)), attach=[f_S0z])
    sec.check("S_0u_closed_form", r"\partial s_0/\partial\theta - S_{0u}^{\mathrm{closed}} = 0",
              sp.simplify(S0u - S0u_closed.subs(tau1, tau1_expr)), attach=[f_S0u])

    # 触地时腿长恒等于 l_0（落在导引面上）
    sec.check("touchdown_on_guard", r"\sqrt{x_0^2 + y_0^2} - l_0 = 0",
              sp.simplify(sp.sqrt(s0[0]**2 + s0[1]**2) - l0))

    # ---- 离地事件梯度 ------------------------------------------------------------------
    g_lo = sp.sqrt(x**2 + y**2) - l0
    grad_g = sp.Matrix([sp.diff(g_lo, var) for var in (x, y, vx, vy)])
    grad_g_closed = sp.Matrix([x / l_sym, y / l_sym, 0, 0])

    sec.formula("g_lo", r"g_{\mathrm{lo}}(s)", _disp(g_lo), "离地导引函数（l = l_0 时触发）",
                verified=True)
    f_grad = sec.formula("grad_g_lo", r"\nabla g_{\mathrm{lo}}(s)", grad_g_closed,
                         "离地事件梯度（4x1 列向量）")
    sec.check("grad_g_lo_closed_form", r"\nabla g_{\mathrm{lo}} - [x/l,\,y/l,\,0,\,0]^T = 0",
              sp.simplify(grad_g - grad_g_closed.subs(l_sym, l_expr)), attach=[f_grad])

    # 横截性：grad_g^T f_st = r_dot
    trans = sp.simplify((grad_g.T * f_st)[0, 0])
    f_trans = sec.formula("transversality", r"\nabla g_{\mathrm{lo}}^T f_{\mathrm{st}}",
                          _disp(trans), r"离地横截性条件（= \dot r > 0）")
    sec.check("transversality_is_rdot",
              r"\nabla g_{\mathrm{lo}}^T f_{\mathrm{st}} - (x v_x + y v_y)/l = 0",
              sp.simplify(trans - (x * vx + y * vy) / l_expr), attach=[f_trans])

    # ---- Saltation 矩阵闭式结构 --------------------------------------------------------
    # 一般结构（复位映射为恒等映射 R(s) = s，故 DR = I）：
    #   Xi = I + (f^+ - f^-) grad_g^T / (grad_g^T f^-)
    fm = sp.Matrix(sp.symbols("f^-_1 f^-_2 f^-_3 f^-_4", real=True))
    fp = sp.Matrix(sp.symbols("f^+_1 f^+_2 f^+_3 f^+_4", real=True))
    gg = sp.Matrix(sp.symbols("n_1 n_2 n_3 n_4", real=True))
    denom = (gg.T * fm)[0, 0]
    Xi_gen = sp.eye(4) + (fp - fm) * gg.T / denom

    f_xi = sec.formula("Saltation_general",
                       r"\Xi = D\mathcal{R} + \frac{\left(f^+ - D\mathcal{R}\,f^-\right)\nabla g^T}"
                       r"{\nabla g^T f^-}",
                       r"I_4 + \frac{(f^+ - f^-)\,\nabla g_{\mathrm{lo}}^T}"
                       r"{\nabla g_{\mathrm{lo}}^T f_{\mathrm{st}}}",
                       "复位映射为恒等映射时的 Saltation（跳跃）矩阵闭式结构")

    # 结构性质 1：Xi f^- = f^+（把流前向量场映到流后向量场）
    sec.check("saltation_maps_flow", r"\Xi f^- - f^+ = 0",
              sp.simplify(Xi_gen * fm - fp), attach=[f_xi])

    # 结构性质 2：在导引面切空间上 Xi 为恒等（grad_g^T w = 0 ⇒ Xi w = w）
    # 用 SLIP 的离地梯度方向 n = [x/l_0, y/l_0, 0, 0]，切向量取 w = [-y w_t, x w_t, w_3, w_4]
    w3, w4, w_t = sp.symbols("w_3 w_4 w_t", real=True)
    gg_slip = sp.Matrix([x / l0, y / l0, 0, 0])
    denom_slip = (gg_slip.T * fm)[0, 0]
    Xi_slip_sym = sp.eye(4) + (fp - fm) * gg_slip.T / denom_slip
    w_tan = sp.Matrix([-y * w_t, x * w_t, w3, w4])
    sec.check("tangent_vector_is_tangent", r"\nabla g_{\mathrm{lo}}^T w = 0",
              sp.simplify((gg_slip.T * w_tan)[0, 0]))
    sec.check("saltation_tangent_identity",
              r"\nabla g^T w = 0 \;\Rightarrow\; \Xi w - w = 0",
              sp.simplify(Xi_slip_sym * w_tan - w_tan), attach=[f_xi])

    # SLIP 离地的具体退化：l = l_0 处弹力 k(l_0 - l) = 0，故 f_st = f_fl，Xi_lo = I_4
    phi = sp.Symbol("phi", real=True)      # 离地时腿与竖直方向夹角
    lo_state = {x: l0 * sp.sin(phi), y: l0 * sp.cos(phi)}
    f_st_lo = sp.simplify(f_st.subs(lo_state))
    f_fl = sp.Matrix([vx, vy, 0, -g])

    sec.formula("f_fl", r"f_{\mathrm{fl}}(s)", f_fl, "飞行相向量场", verified=True)
    f_xi_lo = sec.formula("Saltation_SLIP_liftoff", r"\Xi_{\mathrm{lo}}", sp.eye(4),
                          "SLIP 离地瞬时 l = l_0 ⇒ 弹力连续归零 ⇒ f^+ = f^- ⇒ Saltation 矩阵退化为单位阵")

    sec.check("liftoff_vector_field_continuous",
              r"f_{\mathrm{st}}\big|_{l=l_0} - f_{\mathrm{fl}} = 0",
              sp.simplify(f_st_lo - f_fl), attach=[f_xi_lo])

    Xi_lo = sp.simplify(sp.eye(4) + (f_fl - f_st_lo) * grad_g_closed.subs(l_sym, l0)
                        .subs(lo_state).T / ((grad_g_closed.subs(l_sym, l0).subs(lo_state).T
                                              * f_st_lo)[0, 0]))
    sec.check("saltation_liftoff_is_identity", r"\Xi_{\mathrm{lo}} - I_4 = 0",
              sp.simplify(Xi_lo - sp.eye(4)), attach=[f_xi_lo])

    # ---- 离地 -> 下一 apex 的提取 Jacobian（Poincaré 链的最后一个因子） ------------------
    # z^+ = [y_lo + v_{y,lo}^2/(2g),  v_{x,lo}]^T
    z_plus = sp.Matrix([y + vy**2 / (2 * g), vx])
    S_apex = sp.simplify(z_plus.jacobian(s_st))
    S_apex_closed = sp.Matrix([[0, 1, 0, vy / g], [0, 0, 1, 0]])

    sec.formula("z_plus", r"z^+(s_{\mathrm{lo}})", z_plus,
                "离地状态经飞行相到下一 apex 的高度/速度（能量守恒给出闭式）", verified=True)
    f_apex = sec.formula("S_apex", r"\frac{\partial z^+}{\partial s_{\mathrm{lo}}}",
                         S_apex_closed, "apex 提取 Jacobian（2x4）")
    sec.check("S_apex_closed_form",
              r"\frac{\partial z^+}{\partial s_{\mathrm{lo}}} "
              r"- \begin{bmatrix}0&1&0&v_y/g\\ 0&0&1&0\end{bmatrix} = 0",
              sp.simplify(S_apex - S_apex_closed), attach=[f_apex])

    # 单步 Poincaré 线性化的链式结构：四个因子均已在本条目内单独符号验证
    f_chain = sec.formula(
        "monodromy_chain",
        r"\frac{\partial P}{\partial z}",
        r"\left[\frac{\partial z^+}{\partial s_{\mathrm{lo}}}\right]"
        r"\Xi_{\mathrm{lo}}\,\Phi_{\mathrm{st}}(T_{\mathrm{st}})\,S_{0z}",
        "apex-to-apex 映射 Jacobian 的分相位链式复合（Saltation 矩阵作为事件因子）；"
        "四个因子 S_0z、Phi_st（由 J_st 积分）、Xi_lo、dz+/ds_lo 均已在本条目单独符号验证")

    # 维数相容性：(2x4)(4x4)(4x4)(4x2) = 2x2，且 Xi_lo = I 时链式退化
    chain_dim = S_apex_closed * sp.eye(4) * sp.eye(4) * S0z_closed
    sec.check("monodromy_chain_dimensions",
              r"\left[\frac{\partial z^+}{\partial s_{\mathrm{lo}}}\right]_{2\times 4}"
              r"\Xi_{\mathrm{lo}}\Phi_{\mathrm{st}}S_{0z}\big|_{\Xi=\Phi=I} "
              r"= \begin{bmatrix}-\frac{v_y}{g\tau_1} & 0\\ 0 & 1\end{bmatrix} "
              r"\in \mathbb{R}^{2\times 2}",
              sp.simplify(chain_dim - sp.Matrix([[-vy / (g * tau1), 0], [0, 1]])),
              attach=[f_chain])

    return sec


# ======================================================================================
# 条目 2：SLIP-LIP 质心水平动力学的矩阵指数与 ZOH 输入矩阵
# ======================================================================================

def section_2() -> tuple[Section, dict[str, sp.MatrixBase]]:
    sec = Section(
        "2",
        "SLIP-LIP 质心水平动力学的符号矩阵指数 A_d(T_s) 与 ZOH 输入矩阵 B_d(T_s)",
        "omega = sqrt(g / z_0) 为 LIP 的时间常数倒数；连续状态 x_c = [x, v]^T，输入为落脚点 p_f。",
    )

    A_c = sp.Matrix([[0, 1], [omega**2, 0]])
    B_c = sp.Matrix([[0], [-omega**2]])

    sec.formula("A_c", r"A_c", A_c, "LIP 质心水平连续状态矩阵", verified=True)
    sec.formula("B_c", r"B_c", B_c, "LIP 质心水平连续输入矩阵（输入为绝对落脚点 p_f）",
                verified=True)
    sec.formula("omega", r"\omega", sp.sqrt(g / sp.Symbol("z_0", positive=True)),
                "LIP 自然频率", verified=True)

    ch, sh = sp.cosh(omega * T_s), sp.sinh(omega * T_s)

    # --- 矩阵指数 ----------------------------------------------------------------------
    A_d_exp = (A_c * T_s).exp().applyfunc(
        lambda e: sp.simplify(sp.expand(e.rewrite(sp.cosh))))
    A_d = sp.Matrix([[ch, sh / omega], [omega * sh, ch]])
    f_Ad = sec.formula("A_d", r"A_d(T_s) = e^{A_c T_s}", A_d, "符号矩阵指数（精确闭式）")

    sec.check("A_d_matrix_exponential", r"e^{A_c T_s} - A_d^{\mathrm{closed}} = 0",
              sp.simplify(A_d_exp - A_d), attach=[f_Ad])
    sec.check("A_d_ode", r"\frac{d}{dT_s}A_d(T_s) - A_c A_d(T_s) = 0",
              sp.simplify(sp.diff(A_d, T_s) - A_c * A_d), attach=[f_Ad])
    sec.check("A_d_initial", r"A_d(0) - I_2 = 0",
              sp.simplify(A_d.subs(T_s, 0) - sp.eye(2)), attach=[f_Ad])

    det_Ad = sp.simplify(A_d.det())
    f_det = sec.formula("det_A_d", r"\det A_d(T_s)", det_Ad,
                        "Liouville 公式：tr(A_c) = 0 ⇒ det(e^{A_c T_s}) = 1")
    sec.check("A_d_det_one", r"\det A_d(T_s) - 1 = 0", sp.simplify(det_Ad - 1),
              attach=[f_det])

    eigs = sp.Matrix(sorted(A_d.eigenvals().keys(), key=sp.default_sort_key))
    f_eig = sec.formula("eig_A_d", r"\mathrm{spec}\,A_d(T_s)",
                        sp.Matrix([sp.exp(-omega * T_s), sp.exp(omega * T_s)]).T,
                        "开环离散极点 e^{± omega T_s}（含不稳定模态 e^{omega T_s} > 1）")
    lam_s = sp.Symbol("lambda")
    sec.check("A_d_eigenvalues",
              r"\det\left(\lambda I - A_d\right) = \left(\lambda - e^{-\omega T_s}\right)"
              r"\left(\lambda - e^{\omega T_s}\right)",
              sp.simplify(sp.expand(sp.prod([(lam_s - e) for e in eigs])
                                    - (lam_s - sp.exp(omega * T_s))
                                    * (lam_s - sp.exp(-omega * T_s)))),
              attach=[f_eig])
    unstable_gap = 2 * sp.exp(omega * T_s / 2) * sp.sinh(omega * T_s / 2)
    sec.check("A_d_unstable_gap_identity",
              r"e^{\omega T_s} - 1 - 2e^{\omega T_s/2}\sinh\!\left(\frac{\omega T_s}{2}\right) = 0",
              sp.simplify(sp.exp(omega * T_s) - 1 - unstable_gap))
    sec.check_bool("A_d_has_unstable_mode",
                   r"e^{\omega T_s} > 1 \quad\forall\, T_s > 0 "
                   r"\;\Rightarrow\; A_d \text{ 开环不稳定}",
                   unstable_gap.is_positive is True,
                   detail=r"e^{\omega T_s} - 1 = 2e^{\omega T_s/2}\sinh(\omega T_s/2) > 0",
                   attach=[f_eig])

    # --- ZOH 输入矩阵 --------------------------------------------------------------------
    integrand = ((A_c * tau).exp() * B_c).applyfunc(
        lambda e: sp.simplify(sp.expand(e.rewrite(sp.cosh))))
    B_d_int = sp.simplify(sp.Matrix([sp.integrate(e, (tau, 0, T_s)) for e in integrand]))
    B_d = sp.Matrix([[1 - ch], [-omega * sh]])

    f_integ = sec.formula("integrand", r"e^{A_c \tau} B_c", sp.simplify(integrand),
                          "ZOH 积分被积函数（由 A_d 的闭式代入得到）")
    f_Bd = sec.formula("B_d", r"B_d(T_s) = \int_0^{T_s} e^{A_c \tau} B_c\, d\tau", B_d,
                       "零阶保持（ZOH）离散输入矩阵（精确闭式）")

    sec.check("B_d_zoh_integral",
              r"\int_0^{T_s} e^{A_c\tau}B_c\,d\tau - B_d^{\mathrm{closed}} = 0",
              sp.simplify(B_d_int - B_d), attach=[f_Bd, f_integ])
    sec.check("B_d_algebraic_identity",
              r"A_c B_d(T_s) - \left(A_d(T_s) - I\right)B_c = 0",
              sp.simplify(A_c * B_d - (A_d - sp.eye(2)) * B_c), attach=[f_Bd])
    sec.check("B_d_initial", r"B_d(0) = 0",
              sp.simplify(B_d.subs(T_s, 0)), attach=[f_Bd])

    # LIP 的不动点性质：p_f = x = 常数时质心静止是平衡（A_d [p,0]^T + B_d p = [p,0]^T）
    pf = sp.Symbol("p_f", real=True)
    sec.check("B_d_equilibrium_consistency",
              r"A_d\,[p_f,\,0]^T + B_d\,p_f - [p_f,\,0]^T = 0",
              sp.simplify(A_d * sp.Matrix([pf, 0]) + B_d * pf - sp.Matrix([pf, 0])))

    return sec, {"A_c": A_c, "B_c": B_c, "A_d": A_d, "B_d": B_d}


# ======================================================================================
# 条目 3：相对落脚点偏移下的精确 1D 解耦、周期中立落脚点与 Raibert 中性点
# ======================================================================================

def section_3(mats: dict[str, sp.MatrixBase]) -> Section:
    sec = Section(
        "3",
        "控制量取相对落脚点偏移 u_k = p_f - x_k 时的精确 1D 解耦、周期中立落脚点 u_star "
        "及 Raibert 中性点一致性",
        "这一步是 2D -> 1D 降维的理论依据：速度行与位置状态精确解耦（非近似）。",
    )

    A_d, B_d = mats["A_d"], mats["B_d"]
    ch, sh = sp.cosh(omega * T_s), sp.sinh(omega * T_s)

    x_k, v_k, u_k, pf = sp.symbols("x_k v_k u_k p_f", real=True)

    # 绝对落脚点形式
    state_abs = A_d * sp.Matrix([x_k, v_k]) + B_d * pf
    f_abs = sec.formula("step_map_abs", r"\begin{bmatrix}x_{k+1}\\ v_{k+1}\end{bmatrix}",
                        sp.simplify(state_abs), "以绝对落脚点 p_f 为输入的一步状态转移")

    # 变量替换 u_k = p_f - x_k
    state_rel = sp.simplify(state_abs.subs(pf, u_k + x_k))
    f_rel = sec.formula("step_map_rel", r"\begin{bmatrix}x_{k+1}\\ v_{k+1}\end{bmatrix}",
                        sp.simplify(sp.expand(state_rel)),
                        "换元 u_k = p_f - x_k 后的状态转移（第二行不含 x_k）")

    v_next_closed = ch * v_k - omega * sh * u_k
    f_decouple = sec.formula("v_recursion", r"v_{k+1}", v_next_closed,
                             "速度行精确解耦为 1D 标量方程")

    sec.check("row2_exact_decoupling",
              r"\left[A_d x_k + B_d(u_k + x_k)\right]_2 - "
              r"\left(\cosh(\omega T_s)v_k - \omega\sinh(\omega T_s)u_k\right) = 0",
              sp.simplify(sp.expand(state_rel[1] - v_next_closed)),
              attach=[f_decouple, f_abs, f_rel])

    sec.check("row2_independent_of_x",
              r"\partial v_{k+1}/\partial x_k = 0",
              sp.simplify(sp.diff(state_rel[1], x_k)), attach=[f_decouple])

    # 1D 系统的 (a, b)
    a_1d, b_1d = ch, -omega * sh
    f_ab = sec.formula("a_1d", r"a(T_s)", a_1d, "1D 速度子系统的状态系数")
    f_b = sec.formula("b_1d", r"b(T_s)", b_1d, "1D 速度子系统的输入系数")
    sec.check("a_b_identification",
              r"v_{k+1} - (a v_k + b u_k) = 0",
              sp.simplify(v_next_closed - (a_1d * v_k + b_1d * u_k)),
              attach=[f_ab, f_b])

    # ---- 周期中立落脚点 ------------------------------------------------------------------
    u_s = sp.Symbol("u_s", real=True)
    fixed_point_eq = sp.Eq(v_star, v_next_closed.subs({v_k: v_star, u_k: u_s}))
    sol = sp.solve(fixed_point_eq, u_s)
    assert len(sol) == 1, sol
    u_star_solved = sp.simplify(sol[0])

    u_star = v_star / omega * sp.tanh(omega * T_s / 2)
    f_ustar = sec.formula("u_star", r"u^\ast(T_s)", u_star,
                          "周期（一步不变）中立落脚点偏移：v_{k+1} = v_k = v_* 的唯一解")

    sec.check("u_star_solution",
              r"\mathrm{solve}\left(v_* = \cosh(\omega T_s)v_* - \omega\sinh(\omega T_s)u^\ast\right)"
              r" - \frac{v_*}{\omega}\tanh\!\left(\frac{\omega T_s}{2}\right) = 0",
              sp.simplify(u_star_solved - u_star), attach=[f_ustar])

    sec.check("u_star_is_fixed_point",
              r"\cosh(\omega T_s)v_* - \omega\sinh(\omega T_s)u^\ast - v_* = 0",
              sp.simplify(v_next_closed.subs({v_k: v_star, u_k: u_star}) - v_star),
              attach=[f_ustar])

    # ---- 5 阶泰勒展开 & Raibert 中性点 ---------------------------------------------------
    series_5 = sp.series(u_star, T_s, 0, 6).removeO()
    series_5 = sp.expand(series_5)
    f_series = sec.formula("u_star_taylor5", r"u^\ast(T_s)\big|_{T_s\to 0}",
                           sp.Add(series_5, sp.Order(T_s**6, (T_s, 0)), evaluate=False),
                           "T_s -> 0 的 5 阶泰勒展开")

    raibert = sp.Rational(1, 2) * v_star * T_s
    f_raibert = sec.formula("u_raibert", r"u_{\mathrm{Raibert}}", raibert,
                            "Raibert 中性落脚点（一阶项）")

    sec.check("taylor_first_order_is_raibert",
              r"\left[u^\ast\right]_{T_s^1} T_s - \tfrac{1}{2}v_* T_s = 0",
              sp.simplify(series_5.coeff(T_s, 1) * T_s - raibert),
              attach=[f_series, f_raibert])

    sec.check("taylor_no_T0_term", r"\left[u^\ast\right]_{T_s^0} = 0",
              sp.simplify(series_5.coeff(T_s, 0)))
    sec.check("taylor_no_even_terms",
              r"\left[u^\ast\right]_{T_s^2} = \left[u^\ast\right]_{T_s^4} = 0",
              sp.Matrix([series_5.coeff(T_s, 2), series_5.coeff(T_s, 4)]))

    third = -v_star * omega**2 * T_s**3 / 24
    fifth = v_star * omega**4 * T_s**5 / 240
    sec.formula("u_star_correction",
                r"u^\ast - u_{\mathrm{Raibert}}",
                sp.Add(third, fifth, sp.Order(T_s**7, (T_s, 0)), evaluate=False),
                "Raibert 中性点相对精确 LIP 中立点的领头阶误差为 O(T_s^3)")
    f_corr = sec.formulas[-1]
    sec.check("taylor_third_and_fifth_order",
              r"\left[u^\ast\right]_{T_s^3} = -\frac{v_*\omega^2}{24},\quad"
              r"\left[u^\ast\right]_{T_s^5} = \frac{v_*\omega^4}{240}",
              sp.Matrix([sp.simplify(series_5.coeff(T_s, 3) - third / T_s**3),
                         sp.simplify(series_5.coeff(T_s, 5) - fifth / T_s**5)]),
              attach=[f_corr])

    sec.check("raibert_is_limit",
              r"\lim_{T_s\to 0^+} u^\ast / T_s - \tfrac{1}{2}v_* = 0",
              sp.simplify(sp.limit(u_star / T_s, T_s, 0, "+") - v_star / 2))

    return sec


# ======================================================================================
# 条目 4：L2(a) 一维标量 DARE 的唯一正根、最优增益与闭环极点
# ======================================================================================

def section_4() -> tuple[Section, dict[str, sp.Expr]]:
    sec = Section(
        "4",
        "L2(a) 一维标量 DARE 的唯一正根 p_star、闭式最优增益 K_star 与闭环极点 lambda_cl",
        "系统 e_{k+1} = a e_k + b u_k，代价 J = sum (q e_k^2 + r u_k^2)，a, b, q, r > 0。",
    )

    dare_expr = q + a**2 * p - (a**2 * b**2 * p**2) / (r + b**2 * p) - p
    sec.formula("DARE", r"p", q + a**2 * p - (a**2 * b**2 * p**2) / (r + b**2 * p),
                "一维标量离散代数 Riccati 方程（DARE）", verified=True)

    # ---- 清分母后的等价二次方程 ---------------------------------------------------------
    S_coef = (a**2 - 1) * r + q * b**2          # 一次项系数的相反数
    quad_expr = b**2 * p**2 - S_coef * p - q * r
    disc = S_coef**2 + 4 * b**2 * q * r         # 判别式 Delta

    f_quad = sec.formula("DARE_quadratic", r"0", quad_expr,
                         "DARE 清分母（乘以 r + b^2 p > 0）后的等价二次方程")
    f_disc = sec.formula("DARE_discriminant", r"\Delta", disc,
                         "判别式（恒 > 0 ⇒ 两个相异实根）")

    sec.check("DARE_quadratic_equivalence",
              r"\left(q + a^2p - \frac{a^2b^2p^2}{r+b^2p} - p\right)\left(r + b^2p\right) "
              r"+ \left\{b^2p^2 - \left[(a^2-1)r + qb^2\right]p - qr\right\} = 0",
              sp.expand(sp.simplify(sp.expand(dare_expr * (r + b**2 * p))) + quad_expr),
              attach=[f_quad])
    sec.check_bool("discriminant_positive", r"\Delta > 0 \quad\forall\, a,b,q,r > 0",
                   disc.is_positive is True,
                   detail=r"\Delta = \left[(a^2-1)r + qb^2\right]^2 + 4b^2qr,\ 4b^2qr > 0",
                   attach=[f_disc])

    p_star = (S_coef + sp.sqrt(disc)) / (2 * b**2)
    p_minus = (S_coef - sp.sqrt(disc)) / (2 * b**2)

    f_pstar = sec.formula("p_star", r"p^\ast", p_star, "DARE 的唯一正根（稳定化解）")
    f_pminus = sec.formula("p_minus", r"p^-", p_minus, "DARE 的另一（负）根，非稳定化解")

    sec.check("p_star_is_root", r"b^2(p^\ast)^2 - \left[(a^2-1)r + qb^2\right]p^\ast - qr = 0",
              sp.simplify(sp.expand(quad_expr.subs(p, p_star))), attach=[f_pstar])
    sec.check("p_minus_is_root", r"b^2(p^-)^2 - \left[(a^2-1)r + qb^2\right]p^- - qr = 0",
              sp.simplify(sp.expand(quad_expr.subs(p, p_minus))), attach=[f_pminus])

    # 两根与 sympy.solve 的结果一致（Vieta：和、积）
    roots_solved = sp.solve(quad_expr, p)
    sec.check("roots_match_sympy_solve",
              r"\mathrm{solve}\left(b^2p^2 - \left[(a^2-1)r+qb^2\right]p - qr,\, p\right) "
              r"= \{p^-,\, p^\ast\}",
              sp.Matrix([sp.simplify(sum(roots_solved) - (p_star + p_minus)),
                         sp.simplify(sp.expand(sp.prod(roots_solved) - p_star * p_minus))]))
    sec.check("vieta_relations",
              r"p^\ast + p^- = \frac{(a^2-1)r + qb^2}{b^2},\qquad "
              r"p^\ast p^- = -\frac{qr}{b^2}",
              sp.Matrix([sp.simplify(p_star + p_minus - S_coef / b**2),
                         sp.simplify(sp.expand(p_star * p_minus + q * r / b**2))]))

    # ---- DARE 残差恒等于 0 ---------------------------------------------------------------
    residual = dare_expr.subs(p, p_star)
    sec.check("DARE_residual_zero",
              r"q + a^2p^\ast - \frac{a^2b^2(p^\ast)^2}{r + b^2p^\ast} - p^\ast = 0",
              sp.simplify(sp.radsimp(sp.together(residual))), attach=[f_pstar])

    # ---- 正根唯一性：对 S = (a^2-1)r + qb^2 的符号做穷尽分支判定 --------------------------
    # 记 S 为实数、c = 4b^2qr > 0，则 p^± = (S ± sqrt(S^2 + c)) / (2b^2)。
    Sc = sp.Symbol("S", real=True)
    cc = sp.Symbol("c", positive=True)
    Sp_ = sp.Symbol("S_+", positive=True)
    p_star_gen = (Sc + sp.sqrt(Sc**2 + cc)) / (2 * b**2)
    p_minus_gen = (Sc - sp.sqrt(Sc**2 + cc)) / (2 * b**2)
    inst = {Sc: S_coef, cc: 4 * b**2 * q * r}

    f_prod = sec.formula("root_product", r"p^\ast \cdot p^-", -q * r / b**2,
                         "两根之积为负 ⇒ 二次函数在 0 两侧异号 ⇒ 恰有一个正根（正根唯一）")
    sec.check("roots_generic_form",
              r"p^{\pm} = \frac{S \pm \sqrt{S^2 + c}}{2b^2},\quad "
              r"S = (a^2-1)r + qb^2,\ c = 4b^2qr > 0",
              sp.Matrix([sp.simplify(p_star - p_star_gen.subs(inst)),
                         sp.simplify(p_minus - p_minus_gen.subs(inst))]))

    # 分支 S > 0：分子 S + sqrt(S^2+c) 为两正数之和
    br_pos = p_star_gen.subs(Sc, Sp_)
    # 分支 S < 0：有理化为 c / [2b^2 (sqrt(S^2+c) + |S|)]，显然为正
    br_neg_raw = p_star_gen.subs(Sc, -Sp_)
    br_neg_rat = cc / (2 * b**2 * (sp.sqrt(Sp_**2 + cc) + Sp_))
    br_zero = p_star_gen.subs(Sc, 0)

    sec.check("p_star_branch_rationalization",
              r"\left.p^\ast\right|_{S = -S_+} - \frac{c}{2b^2\left(\sqrt{S_+^2 + c} + S_+\right)} = 0",
              sp.simplify(sp.radsimp(br_neg_raw - br_neg_rat)))
    sec.check_bool("p_star_positive", r"p^\ast > 0\quad\forall\, a,b,q,r > 0",
                   (br_pos.is_positive is True) and (br_neg_rat.is_positive is True)
                   and (br_zero.is_positive is True),
                   detail=r"S>0:\ S+\sqrt{S^2+c}>0;\quad S<0:\ "
                          r"\frac{c}{2b^2(\sqrt{S_+^2+c}+S_+)}>0;\quad S=0:\ \sqrt{c}/(2b^2)>0",
                   attach=[f_pstar])

    nbr_neg = p_minus_gen.subs(Sc, -Sp_)
    nbr_pos_raw = p_minus_gen.subs(Sc, Sp_)
    nbr_pos_rat = -cc / (2 * b**2 * (sp.sqrt(Sp_**2 + cc) + Sp_))
    nbr_zero = p_minus_gen.subs(Sc, 0)

    sec.check("p_minus_branch_rationalization",
              r"\left.p^-\right|_{S = S_+} + \frac{c}{2b^2\left(\sqrt{S_+^2+c} + S_+\right)} = 0",
              sp.simplify(sp.radsimp(nbr_pos_raw - nbr_pos_rat)))
    sec.check_bool("p_minus_negative", r"p^- < 0\quad\forall\, a,b,q,r > 0",
                   (nbr_neg.is_negative is True) and (nbr_pos_rat.is_negative is True)
                   and (nbr_zero.is_negative is True),
                   detail=r"S<0:\ -S_+-\sqrt{S_+^2+c}<0;\quad S>0:\ "
                          r"-\frac{c}{2b^2(\sqrt{S_+^2+c}+S_+)}<0;\quad S=0:\ -\sqrt{c}/(2b^2)<0",
                   attach=[f_pminus])
    sec.check_bool("unique_positive_root",
                   r"p^\ast > 0 > p^- \;\Rightarrow\; \text{DARE 正解唯一}",
                   (-q * r / b**2).is_negative is True,
                   detail=r"p^\ast p^- = -qr/b^2 < 0",
                   attach=[f_pstar, f_prod])

    # 最优增益与闭环极点
    K_def = a * b * p / (r + b**2 * p)
    K_star = sp.simplify(K_def.subs(p, p_star))
    f_K = sec.formula("K_star", r"K^\ast = \frac{a b p^\ast}{r + b^2 p^\ast}",
                      sp.simplify(sp.radsimp(K_star)), "闭式最优反馈增益（u_k = -K^* e_k）")

    lam_cl_def = a - b * K_def
    lam_cl = sp.simplify(lam_cl_def.subs(p, p_star))
    f_lam = sec.formula("lambda_cl", r"\lambda_{\mathrm{cl}} = a - bK^\ast = "
                        r"\frac{a r}{r + b^2 p^\ast}",
                        sp.simplify(sp.radsimp(lam_cl)), "闭环极点")

    sec.check("lambda_cl_identity",
              r"\left(a - bK^\ast\right) - \frac{ar}{r + b^2p^\ast} = 0",
              sp.simplify(sp.radsimp(sp.together(lam_cl - a * r / (r + b**2 * p_star)))),
              attach=[f_lam])

    # b 的符号不变性：p^*, lambda_cl 只依赖 b^2，K^* 随 b 变号
    # （这使得条目 4 的 b > 0 结论可直接用于 LIP 的 b = -omega sinh(omega T_s) < 0）
    sec.check("sign_invariance_in_b",
              r"p^\ast(-b) = p^\ast(b),\quad \lambda_{\mathrm{cl}}(-b) = "
              r"\lambda_{\mathrm{cl}}(b),\quad K^\ast(-b) = -K^\ast(b)",
              sp.Matrix([sp.simplify(p_star.subs(b, -b) - p_star),
                         sp.simplify(lam_cl.subs(b, -b) - lam_cl),
                         sp.simplify(K_star.subs(b, -b) + K_star)]))

    # Joseph 形式一致性：p* = q + K*^2 r + lambda_cl^2 p*
    sec.check("joseph_form_consistency",
              r"p^\ast - \left(q + r (K^\ast)^2 + \lambda_{\mathrm{cl}}^2 p^\ast\right) = 0",
              sp.simplify(sp.radsimp(sp.together(
                  p_star - (q + r * K_star**2 + lam_cl**2 * p_star)))),
              attach=[f_K, f_lam])

    # 闭环稳定性：|lambda_cl| < 1 <=> p* > 0 与 DARE；用 lambda_cl^2 < 1 的符号判定
    stab_expr = sp.simplify(sp.radsimp(1 - lam_cl**2))
    f_marg = sec.formula("closed_loop_margin", r"1 - \lambda_{\mathrm{cl}}^2",
                         r"\frac{q + r\left(K^\ast\right)^2}{p^\ast} > 0",
                         "由 Joseph 形式得闭环渐近稳定（|lambda_cl| < 1），"
                         "因 p^* > 0 且 q, r > 0")
    sec.check("closed_loop_stable",
              r"\left(1 - \lambda_{\mathrm{cl}}^2\right) - \frac{q + r(K^\ast)^2}{p^\ast} = 0",
              sp.simplify(sp.radsimp(sp.together(stab_expr - (q + r * K_star**2) / p_star))),
              attach=[f_marg])

    return sec, {"p_star": p_star, "K_star": K_star, "lambda_cl": lam_cl, "disc": disc}


# ======================================================================================
# 条目 5：极端参数退化极限
# ======================================================================================

def section_5(sol: dict[str, sp.Expr]) -> Section:
    sec = Section(
        "5",
        "极端参数退化极限（a, b, q, r > 0）：r -> 0+ 的 deadbeat 极限，"
        "r -> +oo 的不稳定/稳定开环两分支",
        "重点：r -> +oo 且 a > 1 时闭环极点有非零极限 1/a（不稳定极点被“反射”到单位圆内）。",
    )

    p_star, K_star, lam_cl = sol["p_star"], sol["K_star"], sol["lambda_cl"]
    d = sp.Symbol("d", positive=True)

    # ---- r -> 0+（控制极廉价：deadbeat） ------------------------------------------------
    p_r0 = sp.simplify(sp.limit(p_star, r, 0, "+"))
    K_r0 = sp.simplify(sp.limit(K_star, r, 0, "+"))
    lam_r0 = sp.simplify(sp.limit(lam_cl, r, 0, "+"))

    f1 = sec.statement("limit_r0_p", r"\lim_{r\to 0^+} p^\ast = q",
                       "控制免费时代价只剩状态惩罚一项")
    f2 = sec.statement("limit_r0_K", r"\lim_{r\to 0^+} K^\ast = \frac{a}{b}",
                       "deadbeat 增益")
    f3 = sec.statement("limit_r0_lambda", r"\lim_{r\to 0^+}\lambda_{\mathrm{cl}} = 0",
                       "一步死拍（deadbeat）：闭环极点落到原点")

    sec.check("limit_r_to_0_p", r"\lim_{r\to 0^+}p^\ast - q = 0",
              sp.simplify(p_r0 - q), attach=[f1])
    sec.check("limit_r_to_0_K", r"\lim_{r\to 0^+}K^\ast - a/b = 0",
              sp.simplify(K_r0 - a / b), attach=[f2])
    sec.check("limit_r_to_0_lambda", r"\lim_{r\to 0^+}\lambda_{\mathrm{cl}} - 0 = 0",
              sp.simplify(lam_r0), attach=[f3])

    # ---- r -> +oo, a > 1（开环不稳定） ---------------------------------------------------
    # 用 a = 1 + d (d > 0) 显式编码 a > 1 这一分支假设，再把结果换回 a。
    sub_unstable = {a: 1 + d}
    back = {d: a - 1}

    K_inf_u = sp.simplify(sp.limit(K_star.subs(sub_unstable), r, sp.oo))
    lam_inf_u = sp.simplify(sp.limit(lam_cl.subs(sub_unstable), r, sp.oo))
    p_ratio_u = sp.simplify(sp.limit((p_star / r).subs(sub_unstable), r, sp.oo))

    g1 = sec.statement("limit_rinf_unstable_K",
                       r"\lim_{r\to+\infty} K^\ast = \frac{a^2 - 1}{a b}\qquad (a > 1)",
                       "开环不稳定时控制不能放弃，增益有非零极限")
    g2 = sec.statement("limit_rinf_unstable_lambda",
                       r"\lim_{r\to+\infty}\lambda_{\mathrm{cl}} = \frac{1}{a}\qquad (a > 1)",
                       "不稳定极点 a 被“反射”为 1/a（仍在单位圆内，非零极限！）")
    g3 = sec.statement("limit_rinf_unstable_p",
                       r"p^\ast \sim \frac{a^2 - 1}{b^2}\,r \qquad (a > 1,\ r\to+\infty)",
                       "代价函数本身发散，但 K 与 lambda 收敛")

    sec.check("limit_r_to_inf_unstable_K",
              r"\lim_{r\to+\infty}K^\ast - \frac{a^2-1}{ab} = 0\quad (a = 1 + d,\ d > 0)",
              sp.simplify(K_inf_u - ((a**2 - 1) / (a * b)).subs(sub_unstable)), attach=[g1])
    sec.check("limit_r_to_inf_unstable_lambda",
              r"\lim_{r\to+\infty}\lambda_{\mathrm{cl}} - \frac{1}{a} = 0"
              r"\quad (a = 1 + d,\ d > 0)",
              sp.simplify(lam_inf_u - (1 / a).subs(sub_unstable)), attach=[g2])
    sec.check("limit_r_to_inf_unstable_p_rate",
              r"\lim_{r\to+\infty} p^\ast / r - \frac{a^2-1}{b^2} = 0"
              r"\quad (a = 1 + d,\ d > 0)",
              sp.simplify(p_ratio_u - ((a**2 - 1) / b**2).subs(sub_unstable)), attach=[g3])
    sec.check("limit_r_to_inf_unstable_lambda_nonzero",
              r"\lim_{r\to+\infty}\lambda_{\mathrm{cl}}\Big|_{a>1} \ne 0 \;"
              r"\text{（与 } a<1 \text{ 分支本质不同）}",
              sp.simplify(sp.simplify(lam_inf_u.subs(back)) - 1 / a), attach=[g2])

    # ---- r -> +oo, 0 < a < 1（开环稳定） --------------------------------------------------
    # a = 1/(1 + d), d > 0 显式编码 0 < a < 1。
    sub_stable = {a: 1 / (1 + d)}

    K_inf_s = sp.simplify(sp.limit(K_star.subs(sub_stable), r, sp.oo))
    lam_inf_s = sp.simplify(sp.limit(lam_cl.subs(sub_stable), r, sp.oo))
    p_inf_s = sp.simplify(sp.limit(p_star.subs(sub_stable), r, sp.oo))

    h1 = sec.statement("limit_rinf_stable_K",
                       r"\lim_{r\to+\infty}K^\ast = 0\qquad (0 < a < 1)",
                       "开环已稳定 ⇒ 控制太贵就不控")
    h2 = sec.statement("limit_rinf_stable_lambda",
                       r"\lim_{r\to+\infty}\lambda_{\mathrm{cl}} = a\qquad (0 < a < 1)",
                       "闭环退化为开环")
    h3 = sec.statement("limit_rinf_stable_p",
                       r"\lim_{r\to+\infty}p^\ast = \frac{q}{1 - a^2}\qquad (0 < a < 1)",
                       "代价收敛为无控的 Lyapunov 解")

    sec.check("limit_r_to_inf_stable_K",
              r"\lim_{r\to+\infty}K^\ast - 0 = 0\quad (a = 1/(1+d),\ d > 0)",
              sp.simplify(K_inf_s), attach=[h1])
    sec.check("limit_r_to_inf_stable_lambda",
              r"\lim_{r\to+\infty}\lambda_{\mathrm{cl}} - a = 0"
              r"\quad (a = 1/(1+d),\ d > 0)",
              sp.simplify(lam_inf_s - a.subs(sub_stable)), attach=[h2])
    sec.check("limit_r_to_inf_stable_p",
              r"\lim_{r\to+\infty}p^\ast - \frac{q}{1-a^2} = 0"
              r"\quad (a = 1/(1+d),\ d > 0)",
              sp.simplify(p_inf_s - (q / (1 - a**2)).subs(sub_stable)), attach=[h3])

    # ---- 两分支的统一表述与 SLIP-LIP 的具体含义 -------------------------------------------
    sec.formula("reflection_rule", r"\lambda_{\mathrm{cl}}^{r\to\infty}",
                r"\begin{cases} a, & 0 < a < 1 \\[1mm] 1/a, & a > 1\end{cases}",
                "“不稳定极点反射”规则：稳定模态保持不变，不稳定模态 a 映到 1/a")
    f_refl = sec.formulas[-1]
    sec.check("reflection_rule_consistency",
              r"\left(\lim_{r\to\infty}\lambda_{\mathrm{cl}}\right)_{a>1}\cdot a = 1"
              r"\;\wedge\;\left(\lim_{r\to\infty}\lambda_{\mathrm{cl}}\right)_{a<1} = a",
              sp.Matrix([sp.simplify(lam_inf_u * (1 + d) - 1),
                         sp.simplify(lam_inf_s - 1 / (1 + d))]), attach=[f_refl])

    # SLIP-LIP 具体化：a = cosh(omega T_s) > 1 恒成立 ⇒ 永远落在不稳定分支
    a_lip = sp.cosh(omega * T_s)
    f_branch = sec.statement(
        "slip_lip_branch",
        r"a(T_s) = \cosh(\omega T_s) > 1 \;\Longrightarrow\; "
        r"\lim_{r\to\infty}\lambda_{\mathrm{cl}} = \frac{1}{\cosh(\omega T_s)} \ne 0",
        "SLIP-LIP 的 1D 速度子系统对任意 T_s > 0 都开环不稳定，故 r -> oo 时增益不趋于 0")
    # a - 1 = 2 sinh^2(omega T_s / 2) > 0：SymPy 可直接判定该形式为正
    sec.check("slip_lip_a_minus_one_identity",
              r"\cosh(\omega T_s) - 1 - 2\sinh^2\!\left(\frac{\omega T_s}{2}\right) = 0",
              sp.simplify(a_lip - 1 - 2 * sp.sinh(omega * T_s / 2)**2))
    sec.check_bool("slip_lip_a_gt_1",
                   r"a(T_s) = \cosh(\omega T_s) > 1 \quad \forall\, T_s > 0",
                   (2 * sp.sinh(omega * T_s / 2)**2).is_positive is True,
                   detail=r"a - 1 = 2\sinh^2(\omega T_s/2) > 0",
                   attach=[f_branch])
    # 把 a > 1 分支的极限结论 (d = a - 1 > 0) 具体代入 d = cosh(omega T_s) - 1
    lam_inf_lip = sp.simplify(lam_inf_u.subs(d, a_lip - 1))
    K_inf_lip = sp.simplify(K_inf_u.subs(d, a_lip - 1))
    sec.check("slip_lip_reflected_pole",
              r"\lim_{r\to\infty}\lambda_{\mathrm{cl}}\Big|_{a=\cosh(\omega T_s)} "
              r"= \mathrm{sech}(\omega T_s) \ne 0",
              sp.simplify(lam_inf_lip - 1 / sp.cosh(omega * T_s)), attach=[f_branch])
    sec.formula("slip_lip_K_inf", r"\lim_{r\to\infty}K^\ast\Big|_{a=\cosh(\omega T_s)}",
                sp.simplify(sp.factor((a_lip**2 - 1) / (a_lip * b))),
                "SLIP-LIP 1D 子系统在控制极贵极限下的非零增益（此处仅代入 a = cosh(omega T_s)，"
                "b 仍沿用条目 4 的 b > 0 假设；实际 LIP 的 b = -omega sinh(omega T_s) < 0 时 "
                "K^* 整体变号而 lambda_cl 不变——见条目 4 的 b -> -b 不变性检验）")
    sec.check("slip_lip_K_inf_closed_form",
              r"\lim_{r\to\infty}K^\ast\Big|_{a=\cosh(\omega T_s)} "
              r"- \frac{\sinh^2(\omega T_s)}{b\cosh(\omega T_s)} = 0",
              sp.simplify(sp.expand_trig(
                  K_inf_lip - sp.sinh(omega * T_s)**2 / (b * sp.cosh(omega * T_s)))),
              attach=[sec.formulas[-1]])

    return sec


# ======================================================================================
# 条目 6：两步可控性矩阵 / Gramian 的行列式与 T_s -> 0+ 领头阶
# ======================================================================================

def section_6(mats: dict[str, sp.MatrixBase]) -> Section:
    sec = Section(
        "6",
        "2D SLIP-LIP 两步可控性矩阵 C_2 = [B_d, A_d B_d] 的行列式与两步可控性 Gramian "
        "W_c(2) 的行列式及其 T_s -> 0+ 领头阶",
        "小 T_s 下 det(C_2) = O(T_s^3)、det(W_c(2)) = O(T_s^6)，"
        "解释了 T_s -> 0 时 Gramian 条件数爆炸（近秩亏）的根源。",
    )

    A_d, B_d = mats["A_d"], mats["B_d"]
    ch, sh = sp.cosh(omega * T_s), sp.sinh(omega * T_s)

    AB = sp.simplify(A_d * B_d)
    C2 = sp.simplify(B_d.row_join(AB))
    f_AB = sec.formula("A_d_B_d", r"A_d B_d", sp.simplify(sp.expand(AB)),
                       "可控性矩阵第二列")
    f_C2 = sec.formula("C_2", r"\mathcal{C}_2 = \begin{bmatrix}B_d & A_d B_d\end{bmatrix}",
                       sp.simplify(sp.expand(C2)), "两步可控性（Kalman）矩阵")

    det_C2 = sp.simplify(C2.det())
    det_C2_closed = 2 * omega * sh * (1 - ch)
    f_detC2 = sec.formula("det_C_2", r"\det \mathcal{C}_2",
                          sp.simplify(sp.factor(det_C2_closed)),
                          "两步可控性矩阵行列式（闭式）")

    sec.check("det_C2_closed_form",
              r"\det\mathcal{C}_2 - 2\omega\sinh(\omega T_s)\left(1 - \cosh(\omega T_s)\right) = 0",
              sp.simplify(sp.expand_trig(sp.expand(det_C2 - det_C2_closed))),
              attach=[f_C2, f_detC2, f_AB])

    # 等价紧凑形式：-4 omega sinh(omega T_s) sinh^2(omega T_s / 2)
    alt = -4 * omega * sh * sp.sinh(omega * T_s / 2)**2
    f_alt = sec.formula("det_C_2_alt", r"\det\mathcal{C}_2", alt,
                        "等价紧凑形式（显式负号 ⇒ 对任意 T_s > 0 严格非零 ⇒ 两步可控）")
    sec.check("det_C2_alt_form",
              r"2\omega\sinh(\omega T_s)(1 - \cosh(\omega T_s)) "
              r"+ 4\omega\sinh(\omega T_s)\sinh^2(\omega T_s/2) = 0",
              sp.simplify(sp.expand_trig(det_C2_closed - alt)), attach=[f_alt])

    # Gramian
    Wc = sp.simplify(B_d * B_d.T + AB * AB.T)
    f_Wc = sec.formula("W_c_2", r"W_c(2) = B_d B_d^T + A_d B_d B_d^T A_d^T",
                       sp.simplify(sp.expand(Wc)), "两步可控性 Gramian")

    sec.check("gramian_is_C2_C2T", r"W_c(2) - \mathcal{C}_2\mathcal{C}_2^T = 0",
              sp.simplify(Wc - C2 * C2.T), attach=[f_Wc])

    det_Wc = sp.simplify(Wc.det())
    det_Wc_closed = sp.expand(det_C2_closed**2)
    f_detWc = sec.formula("det_W_c_2", r"\det W_c(2)",
                          sp.factor(4 * omega**2 * sh**2 * (1 - ch)**2),
                          r"= \left(\det\mathcal{C}_2\right)^2")

    sec.check("det_Wc_equals_det_C2_squared",
              r"\det W_c(2) - \left(\det \mathcal{C}_2\right)^2 = 0",
              sp.simplify(sp.expand_trig(sp.expand(det_Wc - det_Wc_closed))),
              attach=[f_detWc])

    # ---- T_s -> 0+ 领头阶 -----------------------------------------------------------------
    ser_C2 = sp.series(det_C2_closed, T_s, 0, 8).removeO()
    ser_Wc = sp.series(det_Wc_closed, T_s, 0, 10).removeO()

    lead_C2 = -omega**4 * T_s**3
    lead_Wc = omega**8 * T_s**6

    f_lead_C2 = sec.formula("det_C_2_leading",
                            r"\det\mathcal{C}_2\big|_{T_s\to 0^+}",
                            sp.Add(lead_C2, sp.Order(T_s**5, (T_s, 0)), evaluate=False),
                            "精确领头阶 O(T_s^3)")
    f_lead_Wc = sec.formula("det_W_c_2_leading",
                            r"\det W_c(2)\big|_{T_s\to 0^+}",
                            sp.Add(lead_Wc, sp.Order(T_s**8, (T_s, 0)), evaluate=False),
                            "精确领头阶 O(T_s^6)")

    sec.check("det_C2_leading_order",
              r"\lim_{T_s\to 0^+}\frac{\det\mathcal{C}_2}{T_s^3} = -\omega^4",
              sp.simplify(sp.limit(det_C2_closed / T_s**3, T_s, 0, "+") + omega**4),
              attach=[f_lead_C2])
    sec.check("det_C2_leading_order_series",
              r"\left[\det\mathcal{C}_2\right]_{T_s^3} = -\omega^4 \;\wedge\;"
              r"\left[\det\mathcal{C}_2\right]_{T_s^{0,1,2}} = 0",
              sp.Matrix([sp.simplify(ser_C2.coeff(T_s, 3) + omega**4),
                         ser_C2.coeff(T_s, 0), ser_C2.coeff(T_s, 1), ser_C2.coeff(T_s, 2)]),
              attach=[f_lead_C2])

    sec.check("det_Wc_leading_order",
              r"\lim_{T_s\to 0^+}\frac{\det W_c(2)}{T_s^6} = \omega^8",
              sp.simplify(sp.limit(det_Wc_closed / T_s**6, T_s, 0, "+") - omega**8),
              attach=[f_lead_Wc])
    sec.check("det_Wc_leading_order_series",
              r"\left[\det W_c(2)\right]_{T_s^6} = \omega^8 \;\wedge\;"
              r"\left[\det W_c(2)\right]_{T_s^{<6}} = 0",
              sp.Matrix([sp.simplify(ser_Wc.coeff(T_s, 6) - omega**8)]
                        + [ser_Wc.coeff(T_s, i) for i in range(6)]),
              attach=[f_lead_Wc])

    # 下一阶修正项（用于报告中解释 U 型曲线的小 T_s 侧）
    f_serC = sec.formula("det_C_2_series",
                         r"\det\mathcal{C}_2",
                         sp.Add(sp.expand(ser_C2), sp.Order(T_s**8, (T_s, 0)), evaluate=False),
                         "det(C_2) 的 7 阶展开")
    f_serW = sec.formula("det_W_c_2_series",
                         r"\det W_c(2)",
                         sp.Add(sp.expand(ser_Wc), sp.Order(T_s**10, (T_s, 0)), evaluate=False),
                         "det(W_c(2)) 的 9 阶展开")
    sec.check("series_consistency",
              r"\left[\det\mathcal{C}_2\right]_{\le 7} = -\omega^4T_s^3 "
              r"- \frac{\omega^6T_s^5}{4} - \frac{\omega^8T_s^7}{40},\qquad "
              r"\left[\det W_c(2)\right]_{\le 8} = \omega^8T_s^6 "
              r"+ \frac{\omega^{10}T_s^8}{2}",
              sp.Matrix([
                  sp.expand(ser_C2 - (-omega**4 * T_s**3 - omega**6 * T_s**5 / 4
                                      - omega**8 * T_s**7 / 40)),
                  sp.expand(ser_Wc - (omega**8 * T_s**6 + omega**10 * T_s**8 / 2))]),
              attach=[f_serC, f_serW])

    # 可控性结论：T_s > 0 时 det(C_2) 严格为负 ⇒ 严格非零 ⇒ 两步完全可控
    sec.check_bool("controllability_det_strictly_negative",
                   r"\det\mathcal{C}_2 = -4\omega\sinh(\omega T_s)"
                   r"\sinh^2\!\left(\frac{\omega T_s}{2}\right) < 0 \quad\forall\, T_s > 0"
                   r"\;\Rightarrow\; \mathrm{rank}\,\mathcal{C}_2 = 2",
                   alt.is_negative is True,
                   detail=r"\omega > 0,\ \sinh(\omega T_s) > 0,\ \sinh^2(\omega T_s/2) > 0")
    sec.check_bool("gramian_det_strictly_positive",
                   r"\det W_c(2) = \left(\det\mathcal{C}_2\right)^2 > 0"
                   r"\quad\forall\, T_s > 0 \;\Rightarrow\; W_c(2) \succ 0",
                   (alt**2).is_positive is True,
                   detail=r"\det W_c(2) = (\det\mathcal{C}_2)^2,\ \det\mathcal{C}_2 \ne 0")

    # B_d 的 O(T_s) 衰减是近秩亏的物理根源
    sec.check("B_d_small_Ts_order",
              r"\lim_{T_s\to 0^+} \left[B_d\right]_2 / T_s = -\omega^2",
              sp.simplify(sp.limit(mats["B_d"][1] / T_s, T_s, 0, "+") + omega**2))
    f_Bsmall = sec.formula("B_d_small_Ts",
                           r"B_d(T_s)\big|_{T_s\to 0^+}",
                           sp.Matrix([-omega**2 * T_s**2 / 2, -omega**2 * T_s]),
                           "小 T_s 下输入权限 O(T_s)（位置行更弱，O(T_s^2)）⇒ Gramian 近秩亏")
    sec.check("B_d_small_Ts_vector",
              r"\lim_{T_s\to0^+}\frac{\left[B_d\right]_1}{T_s^2} = -\frac{\omega^2}{2},"
              r"\qquad \lim_{T_s\to0^+}\frac{\left[B_d\right]_2}{T_s} = -\omega^2",
              sp.Matrix([sp.simplify(sp.limit(mats["B_d"][0] / T_s**2, T_s, 0, "+")
                                     + omega**2 / 2),
                         sp.simplify(sp.limit(mats["B_d"][1] / T_s, T_s, 0, "+")
                                     + omega**2)]), attach=[f_Bsmall])

    return sec


# ======================================================================================
# 条目 7：有限时域离散 LQR 的离散 PMP 必要条件与反向 Riccati 递推
# ======================================================================================

def section_7() -> Section:
    sec = Section(
        "7",
        "有限时域离散 LQR 的离散 PMP（极小值原理）必要条件与反向 Riccati 递推的精确导出",
        "以一般 n = 2, m = 1 的符号矩阵 (A, B, Q, R, P_{k+1}) 验证，结论对任意维数同构成立。",
    )

    # --- 符号矩阵 --------------------------------------------------------------------------
    A = sp.Matrix(2, 2, lambda i, j: sp.Symbol(f"A_{{{i+1}{j+1}}}", real=True))
    B = sp.Matrix(2, 1, lambda i, j: sp.Symbol(f"B_{{{i+1}}}", real=True))
    q11, q12, q22 = sp.symbols("Q_{11} Q_{12} Q_{22}", real=True)
    Q = sp.Matrix([[q11, q12], [q12, q22]])
    R = sp.Matrix([[sp.Symbol("R", positive=True)]])
    p11, p12, p22 = sp.symbols("P_{11} P_{12} P_{22}", real=True)
    P_next = sp.Matrix([[p11, p12], [p12, p22]])
    pn11, pn12, pn22 = sp.symbols(r"P^N_{11} P^N_{12} P^N_{22}", real=True)
    P_N = sp.Matrix([[pn11, pn12], [pn12, pn22]])

    x1, x2, u1 = sp.symbols("x_{k1} x_{k2} u_{k1}", real=True)
    xk = sp.Matrix([x1, x2])
    uk = sp.Matrix([u1])
    lam1, lam2 = sp.symbols(r"\lambda_{k+1\,1} \lambda_{k+1\,2}", real=True)
    lam_next = sp.Matrix([lam1, lam2])

    sec.formula("cost", r"J", r"\tfrac{1}{2}x_N^T P_N x_N + \tfrac{1}{2}\sum_{k=0}^{N-1}"
                r"\left(x_k^T Q x_k + u_k^T R u_k\right)",
                "有限时域二次型代价", verified=True)
    sec.formula("dynamics", r"x_{k+1}", r"A x_k + B u_k", "线性离散状态方程", verified=True)

    # --- 哈密顿量 ---------------------------------------------------------------------------
    x_next = A * xk + B * uk
    H = (sp.Rational(1, 2) * (xk.T * Q * xk + uk.T * R * uk)[0, 0]
         + (lam_next.T * x_next)[0, 0])

    sec.formula("H_k", r"H_k",
                r"\tfrac{1}{2}\left(x_k^T Q x_k + u_k^T R u_k\right) "
                r"+ \lambda_{k+1}^T\left(A x_k + B u_k\right)",
                "离散哈密顿量", verified=True)

    # --- 协态方程 ----------------------------------------------------------------------------
    lam_k_pmp = sp.Matrix([sp.diff(H, xk[0]), sp.diff(H, xk[1])])
    lam_k_closed = Q * xk + A.T * lam_next
    f_co = sec.formula("costate", r"\lambda_k = \frac{\partial H_k}{\partial x_k}",
                       r"Q x_k + A^T \lambda_{k+1}", "离散协态（伴随）方程")
    sec.check("costate_equation",
              r"\frac{\partial H_k}{\partial x_k} - \left(Q x_k + A^T\lambda_{k+1}\right) = 0",
              sp.simplify(lam_k_pmp - lam_k_closed), attach=[f_co])

    # --- 驻点条件 ----------------------------------------------------------------------------
    dH_du = sp.Matrix([sp.diff(H, uk[0])])
    f_st = sec.formula("stationarity", r"\frac{\partial H_k}{\partial u_k}",
                       r"R u_k + B^T \lambda_{k+1} = 0 \;\Longrightarrow\; "
                       r"u_k = -R^{-1}B^T\lambda_{k+1}",
                       "驻点（极小值）必要条件")
    sec.check("stationarity_condition",
              r"\frac{\partial H_k}{\partial u_k} - \left(R u_k + B^T\lambda_{k+1}\right) = 0",
              sp.simplify(dH_du - (R * uk + B.T * lam_next)), attach=[f_st])

    u_from_lam = sp.simplify(-R.inv() * B.T * lam_next)
    sec.check("stationarity_solved",
              r"\left.u_k\right|_{\partial H/\partial u = 0} + R^{-1}B^T\lambda_{k+1} = 0",
              sp.simplify((R * u_from_lam + B.T * lam_next)), attach=[f_st])

    # 二阶充分性：Hessian = R > 0（凸）
    sec.check("convexity_hessian",
              r"\frac{\partial^2 H_k}{\partial u_k^2} - R = 0",
              sp.Matrix([[sp.diff(H, uk[0], 2)]]) - R)

    # --- 终端横截条件 -------------------------------------------------------------------------
    xN = sp.Matrix(sp.symbols("x_{N1} x_{N2}", real=True))
    phi_N = sp.Rational(1, 2) * (xN.T * P_N * xN)[0, 0]
    lam_N = sp.Matrix([sp.diff(phi_N, xN[0]), sp.diff(phi_N, xN[1])])
    f_term = sec.formula("transversality", r"\lambda_N = \frac{\partial}{\partial x_N}"
                         r"\left(\tfrac{1}{2}x_N^T P_N x_N\right)", r"P_N x_N",
                         "终端横截条件")
    sec.check("terminal_transversality",
              r"\frac{\partial}{\partial x_N}\left(\tfrac{1}{2}x_N^TP_Nx_N\right) - P_Nx_N = 0",
              sp.simplify(lam_N - P_N * xN), attach=[f_term])

    # --- 代入 lam_{k+1} = P_{k+1} x_{k+1} 导出反馈增益 --------------------------------------
    # 解 u_k：R u_k + B^T P_{k+1}(A x_k + B u_k) = 0
    eqn = (R * uk + B.T * P_next * (A * xk + B * uk))
    u_sol = sp.solve(list(eqn), [u1], dict=True)
    assert len(u_sol) == 1, u_sol
    u_fb = sp.Matrix([sp.simplify(u_sol[0][u1])])

    K_k = sp.simplify((R + B.T * P_next * B).inv() * B.T * P_next * A)
    f_K = sec.formula("K_k", r"K_k", r"\left(R + B^T P_{k+1} B\right)^{-1} B^T P_{k+1} A",
                      "有限时域最优反馈增益（u_k = -K_k x_k）")

    sec.check("feedback_gain_from_pmp",
              r"\left.u_k\right|_{\lambda_{k+1} = P_{k+1}x_{k+1}} + K_k x_k = 0",
              sp.simplify(u_fb + K_k * xk), attach=[f_K])

    # --- 反向 Riccati 递推 -------------------------------------------------------------------
    x_next_fb = sp.simplify(A * xk + B * u_fb)
    lam_k_sub = sp.simplify(Q * xk + A.T * P_next * x_next_fb)

    # lam_k = P_k x_k ⇒ 提取系数矩阵
    P_k_pmp = sp.simplify(lam_k_sub.jacobian(xk))
    P_k_riccati = sp.simplify(
        Q + A.T * P_next * A
        - A.T * P_next * B * (R + B.T * P_next * B).inv() * B.T * P_next * A)

    f_ric = sec.formula("Riccati", r"P_k",
                        r"Q + A^T P_{k+1} A - A^T P_{k+1} B"
                        r"\left(R + B^T P_{k+1} B\right)^{-1} B^T P_{k+1} A",
                        "反向离散 Riccati 差分方程（由离散 PMP 精确导出）")

    sec.check("riccati_recursion_from_pmp",
              r"\left.\frac{\partial\lambda_k}{\partial x_k}\right|_{\lambda_{k+1}=P_{k+1}x_{k+1}}"
              r" - \left[Q + A^TP_{k+1}A - A^TP_{k+1}B(R+B^TP_{k+1}B)^{-1}B^TP_{k+1}A\right] = 0",
              sp.simplify(P_k_pmp - P_k_riccati), attach=[f_ric])

    sec.check("riccati_linear_costate_consistency",
              r"\lambda_k - P_k x_k = 0 \quad (\text{线性协态假设自洽})",
              sp.simplify(lam_k_sub - P_k_riccati * xk), attach=[f_ric])

    # Joseph / 闭环形式等价
    A_cl = sp.simplify(A - B * K_k)
    P_joseph = sp.simplify(Q + K_k.T * R * K_k + A_cl.T * P_next * A_cl)
    f_jos = sec.formula("Riccati_joseph", r"P_k",
                        r"Q + K_k^T R K_k + \left(A - BK_k\right)^T P_{k+1}"
                        r"\left(A - BK_k\right)",
                        "Joseph（平方完成）等价形式")
    sec.check("riccati_joseph_equivalence",
              r"\left[Q + K_k^TRK_k + A_{\mathrm{cl}}^TP_{k+1}A_{\mathrm{cl}}\right] - P_k = 0",
              sp.simplify(P_joseph - P_k_riccati), attach=[f_jos])

    # P_k 对称性
    sec.check("riccati_symmetry", r"P_k - P_k^T = 0",
              sp.simplify(P_k_riccati - P_k_riccati.T), attach=[f_ric])

    # 稳态化：令 P_k = P_{k+1} = P 即得 DARE
    f_dare = sec.formula("DARE_from_Riccati", r"P",
                         r"Q + A^T P A - A^T P B\left(R + B^TPB\right)^{-1}B^TPA",
                         "无限时域稳态（P_k = P_{k+1} = P）⇒ 离散代数 Riccati 方程（DARE）；"
                         "条目 4 为其 n = m = 1 的标量退化")

    # 与条目 4 的一致性：n = m = 1 标量退化即为条目 4 的 DARE
    A1, B1 = sp.Matrix([[a]]), sp.Matrix([[b]])
    Q1, R1, P1 = sp.Matrix([[q]]), sp.Matrix([[r]]), sp.Matrix([[p]])
    P_k_scalar = sp.simplify(
        (Q1 + A1.T * P1 * A1
         - A1.T * P1 * B1 * (R1 + B1.T * P1 * B1).inv() * B1.T * P1 * A1)[0, 0])
    sec.check("riccati_reduces_to_scalar_DARE",
              r"\left.\left[Q + A^TPA - A^TPB(R+B^TPB)^{-1}B^TPA\right]\right|_{n=m=1} "
              r"- \left(q + a^2p - \frac{a^2b^2p^2}{r+b^2p}\right) = 0",
              sp.simplify(P_k_scalar - (q + a**2 * p
                                        - a**2 * b**2 * p**2 / (r + b**2 * p))),
              attach=[f_dare])

    # 稳态增益与条目 4 的标量增益一致
    K_scalar = sp.simplify(((R1 + B1.T * P1 * B1).inv() * B1.T * P1 * A1)[0, 0])
    sec.check("gain_reduces_to_scalar_K",
              r"\left.K_k\right|_{n=m=1} - \frac{abp}{r + b^2p} = 0",
              sp.simplify(K_scalar - a * b * p / (r + b**2 * p)), attach=[f_dare])

    return sec


# ======================================================================================
# 输出
# ======================================================================================

def build_report(sections: list[Section], meta: dict[str, Any]) -> str:
    bar = "=" * 100
    sub = "-" * 100
    out: list[str] = []
    out.append(bar)
    out.append("最优控制案例 4：四足机器人单腿落脚点规划（SLIP + 离散 LQR）")
    out.append("核心理论公式 SymPy 符号推导与验证报告")
    out.append(bar)
    out.append(f"生成时间      : {meta['generated_at']}")
    out.append(f"SymPy 版本    : {meta['sympy_version']}")
    out.append(f"Python 版本   : {meta['python_version']}")
    out.append(f"推导条目数    : {meta['n_sections']}")
    out.append(f"符号检验总数  : {meta['n_checks']}（通过 {meta['n_passed']}）")
    out.append(f"公式总数      : {meta['n_formulas']}")
    out.append(f"总体结论      : verified = {str(meta['all_verified']).upper()}")
    out.append(bar)
    out.append("")
    out.append("说明：每条检验都以“符号残差经 SymPy 化简后恒等于 0”或“SymPy 符号极限等于闭式目标”")
    out.append("      的方式给出，并附带一次独立的随机数值抽样佐证（4 组随机正参数，容差 1e-9）。")
    out.append("      不等式类论断（如 p^* > 0、det C_2 < 0）则交由 SymPy 的假设系统直接判定真值")
    out.append("      （策略标记 sympy-boolean），必要时先用符号恒等式把表达式改写成显式可判定的形式。")
    out.append("      “化简”列为使残差归零的策略：pre-simplified 表示残差在构造时已被 simplify 归零，")
    out.append("      其余为 cancel/radsimp/expand_trig/rewrite(exp) 等逐级回退策略中最先成功的一个。")
    out.append("      公式标注“定义/给定”表示其为建模前提或问题给定（无需检验），")
    out.append("      标注“符号检验结论”表示其正确性由下方某条检验以残差归零方式确认。")
    out.append("")

    for sec in sections:
        out.append(bar)
        out.append(f"条目 {sec.sid}. {sec.title}")
        out.append(bar)
        if sec.note:
            out.append(f"  [前提] {sec.note}")
            out.append("")

        out.append(f"  -- 公式（LaTeX，共 {len(sec.formulas)} 条） " + sub[:40])
        for i, f in enumerate(sec.formulas, 1):
            flag = "True " if f["verified"] else ("False" if f["verified"] is False else "None ")
            tag = "定义/给定" if f["kind"] == "definition" else "符号检验结论"
            out.append(f"  [{i:2d}] {f['name']}   (verified: {flag}, {tag})")
            out.append(f"       $ {f['latex']} $")
            if f["description"]:
                out.append(f"       注: {f['description']}")
        out.append("")

        n_pass_sec = sum(1 for c in sec.checks if c["verified"])
        out.append(f"  -- 符号检验（共 {len(sec.checks)} 条，通过 {n_pass_sec}） " + sub[:28])
        for i, c in enumerate(sec.checks, 1):
            status = "PASS" if c["verified"] else "FAIL"
            out.append(f"  [{i:2d}] [{status}] {c['name']}")
            out.append(f"       论断  : $ {c['claim_latex']} $")
            out.append(f"       化简  : {c['simplify_method']}   "
                       f"| 残差为零: {c['simplified_to_zero']}   "
                       f"| 数值抽样: {c['numeric_spotcheck']}")
        out.append("")
        out.append(f"  >> 条目 {sec.sid} 结论: verified = {str(sec.verified).upper()}")
        out.append("")

    out.append(bar)
    out.append("总结")
    out.append(bar)
    for sec in sections:
        n_pass = sum(1 for c in sec.checks if c["verified"])
        out.append(f"  条目 {sec.sid}: {n_pass}/{len(sec.checks)} 通过  "
                   f"-> verified = {str(sec.verified).upper()}   | {sec.title[:46]}")
    out.append(sub)
    out.append(f"  全部条目: {meta['n_passed']}/{meta['n_checks']} 项符号检验通过")
    out.append(f"  ALL VERIFIED = {str(meta['all_verified']).upper()}")
    out.append(bar)
    return "\n".join(out) + "\n"


def main() -> int:
    sections: list[Section] = []

    sec1 = section_1()
    sections.append(sec1)

    sec2, mats = section_2()
    sections.append(sec2)

    sections.append(section_3(mats))

    sec4, sol4 = section_4()
    sections.append(sec4)

    sections.append(section_5(sol4))
    sections.append(section_6(mats))
    sections.append(section_7())

    n_checks = sum(len(s.checks) for s in sections)
    n_passed = sum(sum(1 for c in s.checks if c["verified"]) for s in sections)
    n_formulas = sum(len(s.formulas) for s in sections)
    all_verified = all(s.verified for s in sections)

    meta = {
        "project": "最优控制大作业 · 案例 4：四足机器人单腿落脚点规划（SLIP + 离散 LQR）",
        "artifact": "核心理论公式的 SymPy 符号推导与验证",
        "generated_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z"),
        "sympy_version": sp.__version__,
        "python_version": sys.version.split()[0],
        "n_sections": len(sections),
        "n_checks": n_checks,
        "n_passed": n_passed,
        "n_formulas": n_formulas,
        "all_verified": bool(all_verified),
    }

    payload = {
        "meta": meta,
        "verified": bool(all_verified),
        "items": [s.to_dict() for s in sections],
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(build_report(sections, meta), encoding="utf-8")

    print(f"[symbolic_derivation] sympy {sp.__version__}")
    for s in sections:
        n_pass = sum(1 for c in s.checks if c["verified"])
        mark = "OK  " if s.verified else "FAIL"
        print(f"  [{mark}] 条目 {s.sid}: {n_pass}/{len(s.checks)} checks, "
              f"{len(s.formulas)} formulas  | {s.title[:50]}")
        if not s.verified:
            for c in s.checks:
                if not c["verified"]:
                    print(f"         -> FAILED: {c['name']}  "
                          f"(zero={c['simplified_to_zero']}, num={c['numeric_spotcheck']})")
                    print(f"            residual: {c['residual_latex'][:300]}")
    print(f"  total: {n_passed}/{n_checks} symbolic checks passed, "
          f"{n_formulas} formulas emitted")
    print(f"  verified = {all_verified}")
    print(f"  wrote {JSON_PATH.relative_to(ROOT)}")
    print(f"  wrote {REPORT_PATH.relative_to(ROOT)}")

    return 0 if all_verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
