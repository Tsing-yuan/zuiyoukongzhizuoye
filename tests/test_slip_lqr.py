"""基础单元测试：pytest -q tests（约 20 s）。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import scipy.linalg as sla
from slip_lqr.model import Params, apex_map, fd_jacobian, energy_stance, energy_apex
from slip_lqr.sim import nominal, stance_profile, bryson_weights
from slip_lqr.numerics import apex_map_rk4, fixed_point_newton
from slip_lqr.lqr import (dare_scalar_closed, dare_iterate, riccati_finite, riccati_closed_form,
                          batch_qp, pmp_shooting, lift)


@pytest.fixture(scope="module")
def nom():
    return nominal()


def test_fixed_point_and_symmetry(nom):
    assert np.abs(nom["resid"]).max() < 1e-10
    assert abs(nom["th_lo"] - nom["th_td"]) < 1e-9


def test_energy_conservation(nom):
    _, _, _, Z = stance_profile(nom["info"], nom["p"], 1000)
    assert np.abs(energy_stance(Z, nom["p"]) - nom["E"]).max() / nom["E"] < 1e-9


def test_jacobian_variational_vs_fd(nom):
    Af, Bf = fd_jacobian(nom["y"], nom["vx"], nom["s"], nom["p"], eps=1e-6)
    assert np.abs(Af - nom["A"]).max() < 1e-7 and np.abs(Bf - nom["B"]).max() < 1e-7


def test_energy_mode_uncontrollable(nom):
    p = nom["p"]
    gE = np.array([p.m * p.g, p.m * nom["vx"]])
    assert np.abs(gE @ nom["A"] - gE).max() < 1e-8
    assert abs((gE @ nom["B"])[0]) < 1e-7
    sv = np.linalg.svd(np.hstack([nom["B"], nom["A"] @ nom["B"]]))[1]
    assert sv[1] / sv[0] < 1e-10


def test_liftoff_projection_redundant_at_apex(nom):
    info = nom["info"]
    assert np.abs(info["J3"] @ info["Pi"] - info["J3"]).max() < 1e-12


def test_rk4_fourth_order(nom):
    errs = []
    for h in [2e-3, 1e-3, 5e-4]:
        _, A, _, _ = apex_map_rk4(nom["y"], nom["vx"], nom["s"], nom["p"], h)
        errs.append(np.abs(A - nom["A"]).max())
    rate = np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2])
    assert 3.6 < rate[0] < 4.4 and 3.6 < rate[1] < 4.4


def test_newton_fixed_point(nom):
    s, hist = fixed_point_newton(nom["p"], h=2.5e-4)
    assert abs(s - nom["s"]) < 1e-9


def test_dare_three_ways(nom):
    q, r = bryson_weights(nom)
    p1, K1 = dare_scalar_closed(nom["a"], nom["b"], q, r)
    P2, K2, _ = dare_iterate(nom["a"], nom["b"], q, r)
    P3 = sla.solve_discrete_are(np.array([[nom["a"]]]), np.array([[nom["b"]]]), np.array([[q]]), np.array([[r]]))
    assert abs(p1 - P2[0, 0]) < 1e-9 and abs(p1 - P3[0, 0]) < 1e-9


def test_riccati_closed_form(nom):
    q, r = bryson_weights(nom)
    p1, _ = riccati_finite(nom["a"], nom["b"], q, r, q, 12)
    p2, _, _ = riccati_closed_form(nom["a"], nom["b"], q, r, q, 12)
    assert np.abs(p1 - p2).max() < 1e-9


def test_dual_track_linear(nom):
    q, r = bryson_weights(nom)
    a, b = nom["a"], nom["b"]
    u_qp, _, H = batch_qp(a, b, q, r, q, 10, 0.2)
    u_pmp, x, lam, res, _ = pmp_shooting(a, b, q, r, q, 10, 0.2)
    assert np.abs(u_qp - u_pmp).max() < 1e-10
    assert abs(lam[-1] - q * x[-1]) < 1e-12          # 横截条件
    assert np.linalg.eigvalsh(H).min() > 0          # 充分性：Hessian 正定


def test_lift_identity(nom):
    q, r = bryson_weights(nom)
    aN, bN, QN, SN, RN = lift(nom["a"], nom["b"], q, r, 1)
    assert (aN, bN, QN, SN, RN) == (nom["a"], nom["b"], q, 0.0, r)


def test_froude_scaling(nom):
    p = nom["p"]
    ps = p.scaled(2.0)
    ns = nominal(ps, nom["vx"] * np.sqrt(2.0), nom["y"] * 2.0)
    assert abs(ns["a"] - nom["a"]) < 1e-9
    assert abs(ns["b"] * np.sqrt(2.0) - nom["b"]) < 1e-8 * abs(nom["b"])   # b 的量纲为 1/s，时间尺度按 sqrt(lam) 缩放


def test_symbolic_matches_numeric():
    from slip_lqr.sym import check_against_numeric
    _, out = check_against_numeric()
    assert out["dE_dt_simplified"] == "0"
    assert out["J1_maxdiff"] < 1e-12 and out["Jf_maxdiff"] < 1e-9
