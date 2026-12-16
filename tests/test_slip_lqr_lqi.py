"""LQI（标量模型加离散积分器）的单元测试：增广 DARE 残差、闭环稳定、恒值扰动下稳态误差为零。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import scipy.linalg as sla
from slip_lqr.sim import nominal, bryson_weights, lqi_gains, lqr_policy, lqi_policy
from slip_lqr.lqr import dare_residual


@pytest.fixture(scope="module")
def nom():
    return nominal()


def test_lqi_dare(nom):
    q, r = bryson_weights(nom)
    K, P, ev = lqi_gains(nom["a"], nom["b"], q, q / 10, r)
    A = np.array([[nom["a"], 0.0], [1.0, 1.0]]); B = np.array([[nom["b"]], [0.0]])
    Q = np.diag([q, q / 10]); R = np.array([[r]])
    assert np.abs(dare_residual(A, B, Q, R, P)).max() < 1e-8 * np.abs(P).max()
    assert np.allclose(P, sla.solve_discrete_are(A, B, Q, R), rtol=1e-9)      # 手写迭代 vs SciPy
    assert np.abs(ev).max() < 1.0


def test_lqi_rejects_constant_disturbance(nom):
    """线性标量模型 dv+ = a dv + b ds + d：LQR 留下 d/(1 - a + bK) 的稳态偏差，LQI 收敛到零。"""
    q, r = bryson_weights(nom)
    a, b, d = nom["a"], nom["b"], -0.02
    out = {}
    for name, pol in [("lqr", lqr_policy(nom, q, r, ff=False)), ("lqi", lqi_policy(nom, q, r, q / 10, ff=False))]:
        dv = 0.0
        for k in range(200):
            ds = pol(k, nom["y"], nom["vx"] + dv, nom["E"]) - nom["s"]
            dv = a * dv + b * ds + d
        out[name] = dv
    K = lqr_policy(nom, q, r).K
    assert abs(out["lqr"] - d / (1 - a + b * K)) < 1e-12
    assert abs(out["lqr"]) > 1e-3
    assert abs(out["lqi"]) < 1e-10
