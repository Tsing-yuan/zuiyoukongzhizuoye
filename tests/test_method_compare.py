"""方法对照小案例 (e)：间接法（PMP）解的必要条件残差、与细 LGR 伪谱解一致；必要条件检查能识破协态方程的符号错误。"""
import sys, pathlib
CODE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "extra"))
import numpy as np
import pytest
pytest.importorskip("casadi")
import method_compare as mc


@pytest.fixture(scope="module")
def case():
    mc.REPS = 1                                   # 测试里不需要计时
    P = mc.Problem()
    d = mc.solve_lgr(P, 24)
    prm0 = mc.costate_guess(P, d)
    prm, res, _ = mc.solve_indirect(P, prm0)
    return P, d, prm0, prm, res


def test_pmp_necessary_conditions(case):
    P, d, _, prm, res = case
    chk = mc.pmp_check(P, prm)
    assert np.abs(res).max() < 1e-10                       # 终端条件、横截条件、H(T) = 0
    assert chk["costate_res"] < 1e-6                       # 轨迹上的 dlam/dt 与自动微分的 -dH/dz 一致
    assert chk["state_res"] < 1e-6
    assert chk["H_max"] < 1e-8                             # 自治问题：H 沿最优轨迹恒为 0
    assert abs(prm[5]) < 1e-9                              # H(T) = nu_r * rdot(T) = 0 推出 nu_r = 0
    assert np.abs(mc.indirect_solution(P, prm)[1](np.array([0.0, 1.0]))).max() < 1e-10   # r = l0 处腿力为零，u = 0


def test_indirect_matches_fine_lgr(case):
    P, d, _, prm, _ = case
    J = mc.pmp_check(P, prm)["J"]
    assert abs(d["J"] - J) / J < 1e-9
    assert abs(d["T"] - prm[4]) / prm[4] < 1e-9


def test_check_detects_flipped_costate(case):
    """弄坏一处：把 dlam3/dt = -lam1 的符号翻过来，打靶照样可能收敛，但必要条件检查与 J 对照必须报错。"""
    P, d, prm0, _, _ = case

    def flipped(P_, z, lam, u):
        r = mc.costate_rhs(P_, z, lam, u)
        r[2] = -r[2]
        return r
    prm_b, res_b, _ = mc.solve_indirect(P, prm0, costate=flipped, maxfev=200)
    chk = mc.pmp_check(P, prm_b, costate=flipped)
    assert chk["costate_res"] > 1e-3
    passed = np.abs(res_b).max() < 1e-9 and chk["costate_res"] < 1e-6 and abs(chk["J"] - d["J"]) < 1e-9 * d["J"]
    assert not passed
