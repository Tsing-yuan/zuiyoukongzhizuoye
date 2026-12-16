"""HJB（离散 Bellman 方程）残差检查：值函数 V(x) = p x^2 / 2 代入 Bellman 方程，右端的最小化用一维数值搜索单独求，
不经过 Riccati 公式；无限时域（DARE 解）与有限时域（逆向 Riccati 递推）各查一次，并确认检查对 p 的微小误差敏感。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from slip_lqr.sim import nominal, bryson_weights
from slip_lqr.lqr import dare_scalar_closed, riccati_finite


@pytest.fixture(scope="module")
def model():
    nom = nominal()
    q, r = bryson_weights(nom)
    return nom["a"], nom["b"], q, r


def bellman_rhs(x, a, b, q, r, p_next):
    """min_u [ q x^2/2 + r u^2/2 + p_next (a x + b u)^2 / 2 ]，返回最小值与最小点（数值搜索）。"""
    f = lambda u: 0.5 * q * x * x + 0.5 * r * u * u + 0.5 * p_next * (a * x + b * u) ** 2
    u0 = -a * b * p_next * x / (r + b * b * p_next)          # 只用来定搜索区间，结果由数值搜索给出
    span = 1.0 + 10.0 * abs(u0)
    o = minimize_scalar(f, bracket=(u0 - span, u0 + span), method="brent", options=dict(xtol=1e-14))
    return o.fun, o.x


def hjb_residual(a, b, q, r, p, xs):
    """无限时域 Bellman 残差 max |V(x) - min_u[...]| / max V(x)。"""
    res = [abs(0.5 * p * x * x - bellman_rhs(x, a, b, q, r, p)[0]) for x in xs]
    return max(res) / max(0.5 * p * x * x for x in xs)


def test_hjb_infinite_horizon(model):
    a, b, q, r = model
    p, K = dare_scalar_closed(a, b, q, r)
    xs = np.random.default_rng(20261215).uniform(-0.5, 0.5, 40)
    assert hjb_residual(a, b, q, r, p, xs) < 1e-9
    for x in xs[:10]:                                          # 最小点就是 LQR 控制律 u = -K x
        assert abs(bellman_rhs(x, a, b, q, r, p)[1] + K * x) < 1e-7 * (1 + abs(K * x))
    assert hjb_residual(a, b, q, r, p * (1 + 1e-3), xs) > 1e-5  # 检查本身要敏感：p 差千分之一必须查得出


def test_hjb_finite_horizon_dp(model):
    a, b, q, r = model
    pf, N = 3.0 * q, 10
    p, K = riccati_finite(a, b, q, r, pf, N)
    xs = np.random.default_rng(20261216).uniform(-0.5, 0.5, 15)
    for j in range(N):                                         # V_j(x) = min_u [ stage + V_{j+1}(a x + b u) ]
        for x in xs:
            rhs, u = bellman_rhs(x, a, b, q, r, p[j + 1])
            assert abs(0.5 * p[j] * x * x - rhs) <= 1e-9 * (1 + 0.5 * p[j] * x * x)
            assert abs(u + K[j] * x) < 1e-7 * (1 + abs(K[j] * x))
