"""
lqr_solvers.py
==============

Case 4 -- Linear Inverted Pendulum (LIP) walking balance control:
multi-level LQR / MPC solver suite with theory-vs-numerics cross validation.

The module is deliberately self-contained and dependency-light (numpy + scipy
only).  Every solver returns a ``dict`` whose keys are exactly the names used in
the specification, so callers can do ``res["P"]``, ``res["cond_M"]`` etc.

Contents
--------
1.  Plant model
        lip_discrete_matrices           exact ZOH discretisation of the LIP
2.  Structural analysis
        controllability_gramian         finite-step Gramian + conditioning
3.  Algebraic Riccati solvers (four independent levels)
        dare_analytical_1d              closed form, scalar plant
        dare_value_iteration            hand-written backward value iteration
        dare_kleinman_newton            hand-written Kleinman/Hewer (quadratic)
        dare_scipy                      toolbox reference (solve_discrete_are)
        care_scipy                      continuous-time reference (case (a))
    plus residual certificates
        dare_residual, bellman_residual
4.  Finite-horizon dual-track verification, cost convention

        J = 1/2 sum_{k=0}^{N-1} (x_k' Q x_k + u_k' R u_k) + 1/2 x_N' PN x_N

        solve_finite_lqr_dp                     DP / backward Riccati
        solve_finite_lqr_pmp_single_shooting    indirect, single shooting
        solve_finite_lqr_pmp_multiple_shooting  indirect, block-sparse TPBVP
        solve_finite_lqr_direct_qp_kkt          direct, hand-written KKT system
        solve_finite_lqr_direct_qp_scipy        direct, condensed + minimize()
5.  Constrained MPC
        solve_constrained_mpc           box + state-input (friction cone) QP
        solve_box_qp_pgd                hand-written FISTA cross-check

Sign / scaling conventions
--------------------------
*   Control law is ``u = -K x`` throughout.
*   The *algebraic* Riccati section (part 3) uses the textbook un-halved
    Bellman equation ``V(x) = x'Qx + u'Ru + V(Ax+Bu)`` with ``V(x) = x' P x``.
*   The *finite-horizon* section (part 4) uses the 1/2-scaled cost above, whose
    optimal value is ``J* = 1/2 x_0' P_0 x_0`` with the **same** Riccati matrix
    ``P``.  The two conventions are therefore consistent, not contradictory.
*   Costates satisfy ``lam_k = P_k x_k`` and the QP dynamics multipliers satisfy
    ``nu_k = lam_{k+1}`` exactly (verified in the self-check).

Run ``python src/lqr_solvers.py`` to execute the full self-check.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.linalg as sla
import scipy.sparse as ssp
import scipy.sparse.linalg as sspla
from scipy.optimize import minimize

__all__ = [
    "lip_discrete_matrices",
    "controllability_gramian",
    "dare_analytical_1d",
    "dare_value_iteration",
    "dare_kleinman_newton",
    "dare_scipy",
    "care_scipy",
    "dare_residual",
    "bellman_residual",
    "solve_discrete_lyapunov_kron",
    "solve_finite_lqr_dp",
    "solve_finite_lqr_pmp_single_shooting",
    "solve_finite_lqr_pmp_multiple_shooting",
    "solve_finite_lqr_direct_qp_kkt",
    "solve_finite_lqr_direct_qp_scipy",
    "condense_prediction",
    "solve_constrained_mpc",
    "solve_box_qp_pgd",
]

ArrayLike = Union[float, int, Sequence, np.ndarray]


# ======================================================================
# 0.  Small array helpers
# ======================================================================

def _mat(M: ArrayLike, name: str = "M") -> np.ndarray:
    """Coerce to a 2-D float array (scalars become 1x1)."""
    A = np.atleast_2d(np.asarray(M, dtype=float))
    if A.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {A.shape}")
    return A


def _vec(v: ArrayLike, n: Optional[int] = None, name: str = "v") -> np.ndarray:
    """Coerce to a 1-D float array of length ``n``."""
    x = np.asarray(v, dtype=float).reshape(-1)
    if n is not None and x.size != n:
        raise ValueError(f"{name} must have {n} entries, got {x.size}")
    return x


def _sym(M: np.ndarray) -> np.ndarray:
    """Numerically symmetrise."""
    return 0.5 * (M + M.T)


def _scalar(x: ArrayLike) -> float:
    """Extract the single entry of a 1x1 array / 0-d array / scalar.

    ``float()`` on a ``(1, 1)`` array raises in numpy >= 2, hence ``.item()``.
    """
    arr = np.asarray(x, dtype=float)
    if arr.size != 1:
        raise ValueError(f"expected a single element, got shape {arr.shape}")
    return float(arr.reshape(-1)[0])


def _spectral_radius(M: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(M)))) if M.size else 0.0


def _check_shapes(A: np.ndarray, B: np.ndarray, Q: np.ndarray,
                  R: np.ndarray) -> Tuple[int, int]:
    n = A.shape[0]
    if A.shape[1] != n:
        raise ValueError(f"A must be square, got {A.shape}")
    if B.shape[0] != n:
        raise ValueError(f"B must have {n} rows, got {B.shape}")
    m = B.shape[1]
    if Q.shape != (n, n):
        raise ValueError(f"Q must be {(n, n)}, got {Q.shape}")
    if R.shape != (m, m):
        raise ValueError(f"R must be {(m, m)}, got {R.shape}")
    return n, m


# ======================================================================
# 1.  LIP plant model -- exact ZOH discretisation
# ======================================================================

def lip_discrete_matrices(Ts: float, z0: float, g: float = 9.81) -> Dict[str, Any]:
    r"""Exact zero-order-hold discretisation of the Linear Inverted Pendulum.

    Continuous dynamics of the CoM horizontal coordinate ``x`` relative to the
    world, with the Centre-of-Pressure / foot position ``u`` as the input:

    .. math::
        \ddot x = \omega^2 (x - u), \qquad \omega = \sqrt{g / z_0}

    so that with the state :math:`\xi = [x, \dot x]^T`

    .. math::
        A_c = \begin{bmatrix} 0 & 1 \\ \omega^2 & 0 \end{bmatrix}, \quad
        B_c = \begin{bmatrix} 0 \\ -\omega^2 \end{bmatrix}.

    The matrix exponential is available in closed form (the pendulum is a pure
    hyperbolic oscillator), giving the *exact* ZOH pair

    .. math::
        A_d = \begin{bmatrix} \cosh\omega T & \sinh(\omega T)/\omega \\
                              \omega\sinh\omega T & \cosh \omega T\end{bmatrix},
        \quad
        B_d = \begin{bmatrix} 1 - \cosh\omega T \\
                              -\omega \sinh \omega T \end{bmatrix}.

    A 1-D reduction used for the analytically solvable design study tracks the
    step-to-step *velocity-like* coordinate measured relative to the stance
    foot, ``x_{k+1} = a x_k + b u_k`` with ``a = cosh(wT)``, ``b = -w sinh(wT)``.
    Its neutral (fixed-point) foot placement is ``u = u_neutral_coeff * x`` with

    .. math::
        u_{\text{neutral}} = \frac{1-a}{b} = \frac{\cosh\omega T - 1}
        {\omega \sinh \omega T} = \frac{\tanh(\omega T/2)}{\omega},

    i.e. the discrete capture-point gain; this identity is asserted in the
    self-check.

    Parameters
    ----------
    Ts : float
        Sampling period (s), must be > 0.
    z0 : float
        Constant CoM height (m), must be > 0.
    g : float
        Gravity (m/s^2), default 9.81.

    Returns
    -------
    dict with keys
        ``omega``, ``Ac``, ``Bc``, ``Ad``, ``Bd``, ``a``, ``b``,
        ``u_neutral_coeff``, ``Ts``, ``z0``, ``g``, ``AdBd_expm_error``.
    """
    Ts = float(Ts)
    z0 = float(z0)
    g = float(g)
    if Ts <= 0.0:
        raise ValueError("Ts must be positive")
    if z0 <= 0.0:
        raise ValueError("z0 must be positive")
    if g <= 0.0:
        raise ValueError("g must be positive")

    omega = float(np.sqrt(g / z0))
    th = omega * Ts
    ch, sh = float(np.cosh(th)), float(np.sinh(th))

    Ac = np.array([[0.0, 1.0], [omega ** 2, 0.0]])
    Bc = np.array([[0.0], [-omega ** 2]])

    Ad = np.array([[ch, sh / omega],
                   [omega * sh, ch]])
    Bd = np.array([[1.0 - ch],
                   [-omega * sh]])

    # Independent check: ZOH via the augmented block-exponential trick
    #   expm([[Ac, Bc], [0, 0]] * Ts) = [[Ad, Bd], [0, I]]
    n, m = 2, 1
    Maug = np.zeros((n + m, n + m))
    Maug[:n, :n] = Ac
    Maug[:n, n:] = Bc
    Eaug = sla.expm(Maug * Ts)
    err = max(float(np.max(np.abs(Eaug[:n, :n] - Ad))),
              float(np.max(np.abs(Eaug[:n, n:] - Bd))))

    a = ch
    b = -omega * sh
    u_neutral_coeff = float(np.tanh(th / 2.0) / omega)

    return {
        "omega": omega,
        "Ac": Ac, "Bc": Bc,
        "Ad": Ad, "Bd": Bd,
        "a": float(a), "b": float(b),
        "u_neutral_coeff": u_neutral_coeff,
        "Ts": Ts, "z0": z0, "g": g,
        "AdBd_expm_error": err,
    }


# ======================================================================
# 2.  Finite-step controllability Gramian
# ======================================================================

def controllability_gramian(A: ArrayLike, B: ArrayLike, N: int) -> Dict[str, Any]:
    r"""Finite-horizon discrete controllability Gramian.

    .. math::
        W_c = \sum_{j=0}^{N-1} A^j B B^T (A^T)^j

    ``W_c \succ 0`` iff the pair is reachable within ``N`` steps; the smallest
    eigenvalue quantifies *how* reachable (control energy to reach the worst
    direction is :math:`1/\lambda_{\min}`).

    Returns
    -------
    dict with keys
        ``Wc``, ``eigvals`` (ascending), ``lambda_min``, ``lambda_max``,
        ``cond_number``, ``det``, ``rank_ctrl_matrix``, ``ctrl_matrix``,
        ``is_controllable``.
    """
    A = _mat(A, "A")
    B = _mat(B, "B")
    N = int(N)
    n = A.shape[0]
    if A.shape[1] != n:
        raise ValueError("A must be square")
    if B.shape[0] != n:
        raise ValueError("B must have as many rows as A")
    if N < 1:
        raise ValueError("N must be >= 1")

    Wc = np.zeros((n, n))
    AjB = B.copy()                      # A^j B
    cols: List[np.ndarray] = []
    for _ in range(N):
        Wc += AjB @ AjB.T
        cols.append(AjB.copy())
        AjB = A @ AjB
    Wc = _sym(Wc)

    ctrl = np.hstack(cols)
    eigvals = np.linalg.eigvalsh(Wc)
    lam_min = float(eigvals[0])
    lam_max = float(eigvals[-1])
    cond = float(lam_max / lam_min) if lam_min > 0 else float("inf")

    return {
        "Wc": Wc,
        "eigvals": eigvals,
        "lambda_min": lam_min,
        "lambda_max": lam_max,
        "cond_number": cond,
        "det": float(np.linalg.det(Wc)),
        "rank_ctrl_matrix": int(np.linalg.matrix_rank(ctrl)),
        "ctrl_matrix": ctrl,
        "is_controllable": bool(np.linalg.matrix_rank(ctrl) == n),
    }


# ======================================================================
# 3.  Algebraic Riccati solvers
# ======================================================================

def _gain_from_P(A: np.ndarray, B: np.ndarray, R: np.ndarray,
                 P: np.ndarray) -> np.ndarray:
    """K = (R + B'PB)^{-1} B'PA, solved (not inverted)."""
    S = _sym(R + B.T @ P @ B)
    return np.linalg.solve(S, B.T @ P @ A)


def _riccati_step(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray,
                  P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One backward Riccati sweep; returns ``(P_new, K)`` with ``u = -K x``."""
    K = _gain_from_P(A, B, R, P)
    Acl = A - B @ K
    # Joseph-form update: numerically symmetric and PSD-preserving.
    P_new = _sym(Q + K.T @ R @ K + Acl.T @ P @ Acl)
    return P_new, K


def dare_residual(A: ArrayLike, B: ArrayLike, Q: ArrayLike, R: ArrayLike,
                  P: ArrayLike) -> float:
    r"""Frobenius norm of the DARE residual

    .. math::
        \mathcal R(P) = Q + A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A - P .
    """
    A, B, Q, R, P = (_mat(A, "A"), _mat(B, "B"), _mat(Q, "Q"),
                     _mat(R, "R"), _mat(P, "P"))
    _check_shapes(A, B, Q, R)
    S = _sym(R + B.T @ P @ B)
    res = Q + A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(S, B.T @ P @ A) - P
    return float(np.linalg.norm(res, "fro"))


def bellman_residual(A: ArrayLike, B: ArrayLike, Q: ArrayLike, R: ArrayLike,
                     P: ArrayLike, K: ArrayLike,
                     x_samples: ArrayLike) -> Dict[str, Any]:
    r"""Pointwise Bellman certificate for ``V(x) = x^T P x``.

    Checks, for every sample and ``u = -Kx``,

    .. math::
        V(x) \;=\; x^T Q x + u^T R u + V(Ax + Bu).

    (Un-halved convention -- see the module docstring.)

    Parameters
    ----------
    x_samples : array_like, shape (n_samples, n) or (n,)

    Returns
    -------
    dict with keys ``residuals``, ``max_abs``, ``max_rel``, ``V``.
    """
    A, B, Q, R, P, K = (_mat(A, "A"), _mat(B, "B"), _mat(Q, "Q"),
                        _mat(R, "R"), _mat(P, "P"), _mat(K, "K"))
    n, m = _check_shapes(A, B, Q, R)
    if K.shape != (m, n):
        raise ValueError(f"K must be {(m, n)}, got {K.shape}")

    X = np.atleast_2d(np.asarray(x_samples, dtype=float))
    if X.shape[1] != n:
        if X.shape[0] == n:          # tolerate (n, n_samples)
            X = X.T
        else:
            raise ValueError(f"x_samples must have {n} columns")

    U = -(K @ X.T).T                                    # (s, m)
    Xn = (A @ X.T + B @ U.T).T                          # (s, n)

    V = np.einsum("ij,jk,ik->i", X, P, X)
    stage = (np.einsum("ij,jk,ik->i", X, Q, X)
             + np.einsum("ij,jk,ik->i", U, R, U))
    Vn = np.einsum("ij,jk,ik->i", Xn, P, Xn)
    res = V - (stage + Vn)
    scale = np.maximum(np.abs(V), 1e-300)

    return {
        "residuals": res,
        "max_abs": float(np.max(np.abs(res))),
        "max_rel": float(np.max(np.abs(res) / scale)),
        "V": V,
    }


# ---------------------------------------------------------------- 3a ---
def dare_analytical_1d(a: float, b: float, q: float, r: float) -> Dict[str, Any]:
    r"""Closed-form solution of the **scalar** DARE.

    For ``x_{k+1} = a x_k + b u_k`` the DARE
    ``p = q + a^2 p - a^2 b^2 p^2 / (r + b^2 p)``
    clears denominators to the quadratic

    .. math::
        b^2 p^2 + \bigl[r(1-a^2) - q b^2\bigr] p - q r = 0,

    whose unique stabilising (positive) root is

    .. math::
        p^\star = \frac{-\beta + \sqrt{\beta^2 + 4 b^2 q r}}{2 b^2},
        \qquad \beta = r(1-a^2) - q b^2 .

    The degenerate case ``b = 0`` (no actuation) reduces to
    ``p = q / (1 - a^2)`` and requires ``|a| < 1``.

    Returns
    -------
    dict with keys ``p``, ``K``, ``lam_cl``, ``discriminant``, ``residual``,
    ``roots``.
    """
    a, b, q, r = float(a), float(b), float(q), float(r)
    if r <= 0.0:
        raise ValueError("r must be positive")
    if q < 0.0:
        raise ValueError("q must be non-negative")

    if abs(b) < 1e-300:
        if abs(a) >= 1.0:
            raise ValueError("b = 0 with |a| >= 1: plant is not stabilisable")
        p = q / (1.0 - a ** 2)
        K = 0.0
        lam_cl = a
        disc = float("nan")
        roots = (p,)
    else:
        beta = r * (1.0 - a ** 2) - q * b ** 2
        disc = beta ** 2 + 4.0 * (b ** 2) * q * r
        if disc < 0.0:                      # unreachable for q, r >= 0
            raise ValueError("negative discriminant; check q, r signs")
        sq = float(np.sqrt(disc))
        p_plus = (-beta + sq) / (2.0 * b ** 2)
        p_minus = (-beta - sq) / (2.0 * b ** 2)
        roots = (p_minus, p_plus)
        p = p_plus                          # the stabilising root, p >= 0
        K = (b * p * a) / (r + b ** 2 * p)
        lam_cl = a - b * K

    resid = abs(q + a ** 2 * p
                - (a ** 2 * b ** 2 * p ** 2) / (r + b ** 2 * p) - p) \
        if abs(b) >= 1e-300 else abs(q + a ** 2 * p - p)

    return {
        "p": float(p),
        "K": float(K),
        "lam_cl": float(lam_cl),
        "discriminant": disc,
        "roots": roots,
        "residual": float(resid),
    }


# ---------------------------------------------------------------- 3b ---
def dare_value_iteration(A: ArrayLike, B: ArrayLike, Q: ArrayLike, R: ArrayLike,
                         tol: float = 1e-13, max_iter: int = 20000,
                         P0: Optional[ArrayLike] = None) -> Dict[str, Any]:
    r"""Hand-written backward **value iteration** on the discrete Riccati map.

    Iterates the Bellman/Riccati operator
    ``P <- Q + K'RK + (A-BK)'P(A-BK)``, ``K = (R+B'PB)^{-1}B'PA``
    from ``P0`` (default ``Q``) until ``||P_{i+1}-P_i||_F <= tol``.

    Convergence is *linear* with rate ``rho(A-BK*)^2`` -- contrast with
    :func:`dare_kleinman_newton`, which is quadratic.  The stopping increment is
    an under-estimate of the true error by the factor ``1/(1-rate)``, so the
    default ``tol = 1e-13`` is one to two orders tighter than the ``1e-12``
    accuracy actually demanded.

    Returns
    -------
    dict with keys ``P``, ``K``, ``eigvals``, ``n_iter``, ``res_history``,
    ``elapsed_ms``, ``converged``, ``dare_residual``.
    """
    A, B, Q, R = _mat(A, "A"), _mat(B, "B"), _mat(Q, "Q"), _mat(R, "R")
    _check_shapes(A, B, Q, R)
    P = _sym(Q.copy()) if P0 is None else _sym(_mat(P0, "P0").copy())

    res_history: List[float] = []
    converged = False
    t0 = time.perf_counter()
    K = np.zeros((B.shape[1], A.shape[0]))
    n_iter = 0
    for i in range(1, int(max_iter) + 1):
        P_new, K = _riccati_step(A, B, Q, R, P)
        delta = float(np.linalg.norm(P_new - P, "fro"))
        res_history.append(delta)
        P = P_new
        n_iter = i
        if delta <= tol:
            converged = True
            break
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    K = _gain_from_P(A, B, R, P)
    return {
        "P": P,
        "K": K,
        "eigvals": np.linalg.eigvals(A - B @ K),
        "n_iter": n_iter,
        "res_history": np.asarray(res_history),
        "elapsed_ms": float(elapsed_ms),
        "converged": converged,
        "dare_residual": dare_residual(A, B, Q, R, P),
    }


# ---------------------------------------------------------------- aux --
def solve_discrete_lyapunov_kron(Acl: ArrayLike, W: ArrayLike) -> np.ndarray:
    r"""Solve ``P = Acl' P Acl + W`` by Kronecker vectorisation.

    Using ``vec(XYZ) = (Z' (x) X) vec(Y)``,
    ``vec(Acl' P Acl) = (Acl' (x) Acl') vec(P)``, hence

    .. math::
        \bigl(I - A_{cl}^T \otimes A_{cl}^T\bigr)\,\mathrm{vec}(P)
        = \mathrm{vec}(W).

    A direct dense solve -- exact up to round-off and free of the iteration
    count of a doubling scheme.  Requires ``Acl`` Schur-stable (no pair of
    eigenvalues with ``lam_i lam_j = 1``), which Hewer's algorithm guarantees.
    """
    Acl = _mat(Acl, "Acl")
    W = _mat(W, "W")
    n = Acl.shape[0]
    if W.shape != (n, n):
        raise ValueError("W must match Acl in shape")
    M = np.eye(n * n) - np.kron(Acl.T, Acl.T)
    p = np.linalg.solve(M, W.reshape(-1, order="F"))
    return _sym(p.reshape((n, n), order="F"))


def _initial_stabilizing_gain(A: np.ndarray, B: np.ndarray, Q: np.ndarray,
                              R: np.ndarray, max_steps: int = 1000
                              ) -> Tuple[np.ndarray, str]:
    """Find a Schur-stabilising ``K`` (``u = -Kx``) to seed Hewer's iteration.

    Strategy 1: sweep the finite-horizon Riccati recursion and return the first
    gain whose closed loop is strictly inside the unit disc -- this needs only
    the data already at hand and is what textbooks suggest.

    Strategy 2 (fallback): pole placement onto a damped disc of radius 0.5.
    """
    P = _sym(Q + 1e-9 * np.eye(A.shape[0]))
    for i in range(1, int(max_steps) + 1):
        P, K = _riccati_step(A, B, Q, R, P)
        if _spectral_radius(A - B @ K) < 1.0 - 1e-10:
            return K, f"finite-horizon Riccati ({i} steps)"

    try:                                              # pragma: no cover
        from scipy.signal import place_poles
        n = A.shape[0]
        poles = 0.5 * np.exp(1j * np.linspace(0.3, 2.4, n)) if n > 1 \
            else np.array([0.5])
        if n > 1:
            poles = np.real_if_close(np.sort_complex(poles))
            poles = np.linspace(0.2, 0.6, n)          # real, distinct, stable
        K = place_poles(A, B, poles).gain_matrix
        if _spectral_radius(A - B @ K) < 1.0:
            return np.asarray(K, dtype=float), "pole placement"
    except Exception:
        pass

    raise RuntimeError("could not find a stabilising initial gain; "
                       "is (A, B) stabilisable?")


# ---------------------------------------------------------------- 3c ---
def dare_kleinman_newton(A: ArrayLike, B: ArrayLike, Q: ArrayLike, R: ArrayLike,
                         K0: Optional[ArrayLike] = None, tol: float = 1e-13,
                         max_iter: int = 100) -> Dict[str, Any]:
    r"""Hand-written **Kleinman / Hewer** Newton iteration for the DARE.

    Newton's method applied to the Riccati operator decouples into a policy
    evaluation + policy improvement pair.  Given a stabilising ``K_i``:

    1.  *Policy evaluation* -- solve the discrete Lyapunov equation

        .. math::
            P_i = (A - B K_i)^T P_i (A - B K_i) + Q + K_i^T R K_i

        (done exactly via :func:`solve_discrete_lyapunov_kron`).

    2.  *Policy improvement* --
        :math:`K_{i+1} = (R + B^T P_i B)^{-1} B^T P_i A`.

    Hewer's theorem: if ``K_0`` is stabilising then every ``K_i`` is
    stabilising, ``P_i`` decreases monotonically to ``P*`` and convergence is
    **quadratic**.  When ``K0`` is omitted a stabilising seed is generated
    automatically (finite-horizon Riccati sweep, pole placement as fallback).

    Returns
    -------
    dict with keys ``P``, ``K``, ``eigvals``, ``n_iter``, ``res_history``,
    ``elapsed_ms``, ``converged``, ``dare_residual``, ``K0``, ``K0_source``.
    """
    A, B, Q, R = _mat(A, "A"), _mat(B, "B"), _mat(Q, "Q"), _mat(R, "R")
    n, m = _check_shapes(A, B, Q, R)

    t0 = time.perf_counter()
    if K0 is None:
        K, k0_source = _initial_stabilizing_gain(A, B, Q, R)
    else:
        K = _mat(K0, "K0")
        if K.shape != (m, n):
            raise ValueError(f"K0 must be {(m, n)}, got {K.shape}")
        if _spectral_radius(A - B @ K) >= 1.0:
            raise ValueError("supplied K0 is not Schur-stabilising")
        k0_source = "user supplied"
    K0_used = K.copy()

    res_history: List[float] = []
    converged = False
    P = np.zeros((n, n))
    n_iter = 0
    for i in range(1, int(max_iter) + 1):
        Acl = A - B @ K
        W = _sym(Q + K.T @ R @ K)
        P = solve_discrete_lyapunov_kron(Acl, W)       # policy evaluation
        K_new = _gain_from_P(A, B, R, P)               # policy improvement

        res = dare_residual(A, B, Q, R, P)
        res_history.append(res)
        dK = float(np.linalg.norm(K_new - K, "fro"))
        K = K_new
        n_iter = i
        if res <= tol or dK <= tol:
            converged = True
            break
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    return {
        "P": P,
        "K": K,
        "eigvals": np.linalg.eigvals(A - B @ K),
        "n_iter": n_iter,
        "res_history": np.asarray(res_history),
        "elapsed_ms": float(elapsed_ms),
        "converged": converged,
        "dare_residual": dare_residual(A, B, Q, R, P),
        "K0": K0_used,
        "K0_source": k0_source,
    }


# ---------------------------------------------------------------- 3d ---
def dare_scipy(A: ArrayLike, B: ArrayLike, Q: ArrayLike,
               R: ArrayLike) -> Dict[str, Any]:
    """Toolbox reference: ``scipy.linalg.solve_discrete_are`` (SDA / QZ)."""
    A, B, Q, R = _mat(A, "A"), _mat(B, "B"), _mat(Q, "Q"), _mat(R, "R")
    _check_shapes(A, B, Q, R)
    t0 = time.perf_counter()
    P = _sym(sla.solve_discrete_are(A, B, Q, R))
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    K = _gain_from_P(A, B, R, P)
    return {
        "P": P,
        "K": K,
        "eigvals": np.linalg.eigvals(A - B @ K),
        "elapsed_ms": float(elapsed_ms),
        "dare_residual": dare_residual(A, B, Q, R, P),
    }


def care_scipy(Ac: ArrayLike, Bc: ArrayLike, Qc: ArrayLike,
               Rc: ArrayLike) -> Dict[str, Any]:
    r"""Continuous-time reference for the small case (a).

    Solves ``A'P + PA - PBR^{-1}B'P + Q = 0`` and returns ``K = R^{-1}B'P``
    with closed-loop spectrum of ``A - BK`` (Hurwitz).
    """
    Ac, Bc, Qc, Rc = (_mat(Ac, "Ac"), _mat(Bc, "Bc"),
                      _mat(Qc, "Qc"), _mat(Rc, "Rc"))
    _check_shapes(Ac, Bc, Qc, Rc)
    t0 = time.perf_counter()
    P = _sym(sla.solve_continuous_are(Ac, Bc, Qc, Rc))
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    K = np.linalg.solve(_sym(Rc), Bc.T @ P)
    res = Ac.T @ P + P @ Ac - P @ Bc @ np.linalg.solve(_sym(Rc), Bc.T @ P) + Qc
    return {
        "P": P,
        "K": K,
        "eigvals": np.linalg.eigvals(Ac - Bc @ K),
        "elapsed_ms": float(elapsed_ms),
        "care_residual": float(np.linalg.norm(res, "fro")),
    }


# ======================================================================
# 4.  Finite-horizon dual-track verification
# ======================================================================
#
#   J = 1/2 sum_{k=0}^{N-1}(x_k' Q x_k + u_k' R u_k) + 1/2 x_N' PN x_N
#
#   PMP (discrete minimum principle) with
#       H_k = 1/2 (x_k'Qx_k + u_k'Ru_k) + lam_{k+1}'(A x_k + B u_k)
#   gives
#       state:           x_{k+1} = A x_k + B u_k,            x_0 given
#       costate:         lam_k   = Q x_k + A' lam_{k+1}
#       stationarity:    R u_k + B' lam_{k+1} = 0
#       transversality:  lam_N   = PN x_N
#   and the DP solution satisfies lam_k = P_k x_k.
# ----------------------------------------------------------------------

def _finite_cost(Q: np.ndarray, R: np.ndarray, PN: np.ndarray,
                 X: np.ndarray, U: np.ndarray) -> float:
    """Evaluate the 1/2-scaled finite-horizon cost from trajectories."""
    J = 0.0
    N = U.shape[0]
    for k in range(N):
        J += float(X[k] @ Q @ X[k] + U[k] @ R @ U[k])
    J += float(X[N] @ PN @ X[N])
    return 0.5 * J


def _pmp_residuals(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray,
                   PN: np.ndarray, x0: np.ndarray, X: np.ndarray,
                   U: np.ndarray, Lam: np.ndarray) -> Dict[str, float]:
    """Max-norm violation of each first-order optimality condition.

    Both absolute and *relative* residuals are reported.  The relative version
    divides each condition by the largest term entering it, which matters
    because e.g. the costate equation contains ``Q x_k`` with ``Q ~ 100``: an
    absolute residual of 1e-11 there is a *relative* residual of 1e-13, and only
    the latter is a meaningful accuracy statement.  Keys ``*_rel`` and
    ``max_rel`` carry the normalised values.

    The normalisation is deliberately **global over the horizon**, i.e.
    ``max_k |res_k| / max_k |term_k|``, not a per-step ratio.  A stabilising
    trajectory decays towards the origin, so at late ``k`` every term in a
    condition is ~0 while the absolute residual sits on the round-off floor;
    a per-step ratio there divides noise by noise and reports a meaninglessly
    huge "relative" error.  Dividing by the horizon-wide scale asks the
    well-posed question: how large is the worst violation compared with the
    size of the quantities the equation actually balances?
    """
    N = U.shape[0]
    inf = lambda v: float(np.max(np.abs(v))) if np.size(v) else 0.0

    def worst(terms_fn) -> Tuple[float, float]:
        """(max_k |residual_k|, that value / max_k max|term_k|)."""
        a_best, scale = 0.0, 1e-300
        for k in range(N):
            res, terms = terms_fn(k)
            a_best = max(a_best, inf(res))
            scale = max([scale] + [inf(t) for t in terms])
        return a_best, a_best / scale

    dyn, dyn_r = worst(lambda k: (X[k + 1] - (A @ X[k] + B @ U[k]),
                                  (X[k + 1], A @ X[k], B @ U[k])))
    cos, cos_r = worst(lambda k: (Lam[k] - (Q @ X[k] + A.T @ Lam[k + 1]),
                                  (Lam[k], Q @ X[k], A.T @ Lam[k + 1])))
    sta, sta_r = worst(lambda k: (R @ U[k] + B.T @ Lam[k + 1],
                                  (R @ U[k], B.T @ Lam[k + 1])))
    # Transversality is a single terminal equation, so unlike the per-step
    # conditions it has no horizon to take a scale from.  Normalising by the
    # *terminal* values alone would divide the round-off floor by a costate
    # that has already decayed to ~0 (a stabilising trajectory makes lam_N tiny
    # by construction), so the scale is taken trajectory-wide.
    tra = inf(Lam[N] - PN @ X[N])
    tra_r = tra / max(inf(Lam), inf(PN @ X[N]), 1e-300)
    ini = inf(X[0] - x0)
    ini_r = ini / max(inf(x0), 1e-300)

    out = {"dynamics": dyn, "costate": cos, "stationarity": sta,
           "transversality": tra, "initial": ini}
    out["max"] = max(out.values())
    out.update({"dynamics_rel": dyn_r, "costate_rel": cos_r,
                "stationarity_rel": sta_r, "transversality_rel": tra_r,
                "initial_rel": ini_r})
    out["max_rel"] = max(dyn_r, cos_r, sta_r, tra_r, ini_r)
    return out


def _prepare_finite(A, B, Q, R, PN, x0, N):
    A, B, Q, R, PN = (_mat(A, "A"), _mat(B, "B"), _mat(Q, "Q"),
                      _mat(R, "R"), _mat(PN, "PN"))
    n, m = _check_shapes(A, B, Q, R)
    if PN.shape != (n, n):
        raise ValueError(f"PN must be {(n, n)}, got {PN.shape}")
    x0 = _vec(x0, n, "x0")
    N = int(N)
    if N < 1:
        raise ValueError("N must be >= 1")
    return A, B, _sym(Q), _sym(R), _sym(PN), x0, N, n, m


# ---------------------------------------------------------------- DP ---
def solve_finite_lqr_dp(A: ArrayLike, B: ArrayLike, Q: ArrayLike, R: ArrayLike,
                        PN: ArrayLike, x0: ArrayLike, N: int) -> Dict[str, Any]:
    r"""Dynamic programming / backward Riccati recursion (the ground truth).

    Backward sweep ``P_N = PN``,
    ``K_k = (R+B'P_{k+1}B)^{-1}B'P_{k+1}A``,
    ``P_k = Q + K_k'RK_k + (A-BK_k)'P_{k+1}(A-BK_k)``;
    forward rollout ``u_k = -K_k x_k``; optimal cost ``J = 1/2 x_0'P_0 x_0``.

    Costates are recovered as ``lam_k = P_k x_k`` (proved equivalent to the PMP
    costate in the module docstring).

    Returns
    -------
    dict with keys ``X`` (N+1, n), ``U`` (N, m), ``Lam`` (N+1, n), ``J``,
    ``P_seq`` (N+1, n, n), ``K_seq`` (N, m, n), ``J_from_P``, ``pmp_residuals``.
    """
    A, B, Q, R, PN, x0, N, n, m = _prepare_finite(A, B, Q, R, PN, x0, N)

    P_seq = np.zeros((N + 1, n, n))
    K_seq = np.zeros((N, m, n))
    P_seq[N] = PN
    for k in range(N - 1, -1, -1):
        P_next, K = _riccati_step(A, B, Q, R, P_seq[k + 1])
        P_seq[k] = P_next
        K_seq[k] = K

    X = np.zeros((N + 1, n))
    U = np.zeros((N, m))
    X[0] = x0
    for k in range(N):
        U[k] = -K_seq[k] @ X[k]
        X[k + 1] = A @ X[k] + B @ U[k]

    Lam = np.einsum("kij,kj->ki", P_seq, X)

    J = _finite_cost(Q, R, PN, X, U)
    return {
        "X": X, "U": U, "Lam": Lam, "J": J,
        "P_seq": P_seq, "K_seq": K_seq,
        "J_from_P": 0.5 * float(x0 @ P_seq[0] @ x0),
        "pmp_residuals": _pmp_residuals(A, B, Q, R, PN, x0, X, U, Lam),
    }


# ------------------------------------------------- PMP single shooting --
def solve_finite_lqr_pmp_single_shooting(A: ArrayLike, B: ArrayLike,
                                         Q: ArrayLike, R: ArrayLike,
                                         PN: ArrayLike, x0: ArrayLike,
                                         N: int) -> Dict[str, Any]:
    r"""Indirect method -- **single (forward) shooting** on the TPBVP.

    The unknown is the initial costate ``lam_0``.  Eliminating ``u`` through
    stationarity and *forward*-propagating the costate equation,

    .. math::
        \lambda_{k+1} = A^{-T}\bigl(\lambda_k - Q x_k\bigr), \qquad
        u_k = -R^{-1} B^T \lambda_{k+1},

    the pair ``z_k = [x_k; lam_k]`` obeys the linear recursion ``z_{k+1} = T z_k``
    with

    .. math::
        T = \begin{bmatrix} A + B R^{-1} B^T A^{-T} Q & -B R^{-1} B^T A^{-T} \\
                            -A^{-T} Q & A^{-T} \end{bmatrix}.

    Writing :math:`\Phi = T^N` in blocks, the transversality condition
    ``lam_N = PN x_N`` becomes the ``n x n`` shooting system

    .. math::
        \underbrace{\bigl(\Phi_{\lambda\lambda} - P_N \Phi_{x\lambda}\bigr)}_{M}
        \lambda_0 = \bigl(P_N \Phi_{xx} - \Phi_{\lambda x}\bigr) x_0 .

    Where the ill-conditioning actually lives
    ----------------------------------------
    ``T`` is symplectic-like: its spectrum is the reciprocal set
    ``{mu_i, 1/mu_i}`` with ``|mu_i| = 1/|lam_i(A-BK^\star)|``.  Forming
    ``Phi = T^N`` therefore amplifies by ``rho(T)^N = rho(A_{cl})^{-N}`` and
    ``cond(Phi) ~ rho(A_{cl})^{-2N}`` -- *this* is the exponential blow-up that
    destroys single shooting, and the achievable accuracy is
    ``~ eps * growth_factor``.

    Note carefully that ``cond_M`` -- the condition number of the ``n x n``
    shooting matrix itself -- does **not** have to grow, and for this plant it
    does not: ``Phi`` collapses onto the ``n``-dimensional dominant (unstable)
    invariant subspace, so *both* blocks of ``M`` are scaled by the same
    ``rho(T)^N`` and the factor cancels in the singular-value *ratio*,
    leaving ``cond_M`` oscillating at ``O(10^2..10^3)``.  The information about
    ``lam_0`` is destroyed by cancellation while building and inverting the
    huge-but-balanced ``Phi``, not by a rank deficiency in ``M``.  The honest
    blow-up diagnostics are hence ``growth_factor`` and ``cond_Phi``, both
    returned below and both asserted in the self-check; ``cond_M`` is reported
    for completeness.

    Requires ``A`` invertible (true for any ZOH-sampled plant).

    Returns
    -------
    dict with keys ``X``, ``U``, ``Lam``, ``J``, ``cond_M``, ``pmp_residuals``,
    ``M``, ``lam0``, ``T``, ``Phi``, ``T_eigvals``, ``cond_Phi``,
    ``growth_factor``, ``rho_T``, ``accuracy_estimate``.
    """
    A, B, Q, R, PN, x0, N, n, m = _prepare_finite(A, B, Q, R, PN, x0, N)

    detA = float(np.linalg.det(A))
    if abs(detA) < 1e-300:
        raise ValueError("single shooting needs an invertible A "
                         "(forward costate propagation)")
    AmT = np.linalg.inv(A).T                      # A^{-T}
    Rinv_Bt = np.linalg.solve(R, B.T)             # R^{-1} B'
    BRBt_AmT = B @ Rinv_Bt @ AmT

    T = np.block([
        [A + BRBt_AmT @ Q, -BRBt_AmT],
        [-AmT @ Q,          AmT],
    ])

    Phi = np.linalg.matrix_power(T, N)
    Pxx, Pxl = Phi[:n, :n], Phi[:n, n:]
    Plx, Pll = Phi[n:, :n], Phi[n:, n:]

    M = Pll - PN @ Pxl
    rhs = (PN @ Pxx - Plx) @ x0
    cond_M = float(np.linalg.cond(M))
    try:
        lam0 = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        lam0 = np.linalg.lstsq(M, rhs, rcond=None)[0]

    # Forward sweep with the recovered lam_0.
    X = np.zeros((N + 1, n))
    U = np.zeros((N, m))
    Lam = np.zeros((N + 1, n))
    X[0], Lam[0] = x0, lam0
    for k in range(N):
        Lam[k + 1] = AmT @ (Lam[k] - Q @ X[k])
        U[k] = -(Rinv_Bt @ Lam[k + 1])
        X[k + 1] = A @ X[k] + B @ U[k]

    growth_factor = float(np.linalg.norm(Phi, 2))
    cond_Phi = float(np.linalg.cond(Phi))
    rho_T = _spectral_radius(T)

    J = _finite_cost(Q, R, PN, X, U)
    return {
        "X": X, "U": U, "Lam": Lam, "J": J,
        "cond_M": cond_M,
        "pmp_residuals": _pmp_residuals(A, B, Q, R, PN, x0, X, U, Lam),
        "M": M, "lam0": lam0, "T": T, "Phi": Phi,
        "T_eigvals": np.linalg.eigvals(T),
        "growth_factor": growth_factor,
        "cond_Phi": cond_Phi,
        "rho_T": rho_T,
        # Attainable accuracy of the shooting solve, ~ unit round-off times the
        # amplification incurred by forming Phi = T^N.
        "accuracy_estimate": float(np.finfo(float).eps * growth_factor),
    }


# ----------------------------------------------- PMP multiple shooting --
def solve_finite_lqr_pmp_multiple_shooting(A: ArrayLike, B: ArrayLike,
                                           Q: ArrayLike, R: ArrayLike,
                                           PN: ArrayLike, x0: ArrayLike,
                                           N: int,
                                           sparse_threshold: int = 400
                                           ) -> Dict[str, Any]:
    r"""Indirect method -- **multiple shooting** / block-sparse linear TPBVP.

    Instead of propagating (and amplifying) a single unknown, *all* nodes
    ``x_0..x_N, lam_0..lam_N`` are unknowns and every optimality condition is
    imposed as one block row.  With ``u_k = -R^{-1}B'lam_{k+1}`` eliminated, the
    unknown vector ``z = [x_0..x_N, lam_0..lam_N]`` of dimension ``2n(N+1)``
    solves the square block-banded system

    ======  ===========================================================
    rows    equation
    ======  ===========================================================
    init    ``x_0 = x0``
    dyn     ``-A x_k + x_{k+1} + B R^{-1}B' lam_{k+1} = 0``,  k<N
    costate ``-Q x_k + lam_k - A' lam_{k+1} = 0``,            k<N
    trans   ``lam_N - PN x_N = 0``
    ======  ===========================================================

    Because no block is raised to the ``N``-th power, ``cond_sys`` stays
    ``O(1)``-ish in ``N``: the error is *distributed* over the nodes rather than
    accumulated.  ``A`` need **not** be invertible here.

    Large systems are assembled and solved sparsely (CSC + SuperLU); the
    condition number is reported from the dense form when affordable.

    Returns
    -------
    dict with keys ``X``, ``U``, ``Lam``, ``J``, ``cond_sys``,
    ``pmp_residuals``, ``linsys_residual``, ``dim``, ``sparsity``.
    """
    A, B, Q, R, PN, x0, N, n, m = _prepare_finite(A, B, Q, R, PN, x0, N)

    Rinv_Bt = np.linalg.solve(R, B.T)             # R^{-1} B'
    BRBt = B @ Rinv_Bt
    dim = 2 * n * (N + 1)

    def ix(k: int) -> slice:                      # x_k block columns
        return slice(k * n, (k + 1) * n)

    def il(k: int) -> slice:                      # lam_k block columns
        return slice(n * (N + 1) + k * n, n * (N + 1) + (k + 1) * n)

    S = ssp.lil_matrix((dim, dim))
    rhs = np.zeros(dim)
    I = np.eye(n)

    row = 0
    # (1) initial condition
    S[row:row + n, ix(0)] = I
    rhs[row:row + n] = x0
    row += n
    # (2) forward dynamics
    for k in range(N):
        S[row:row + n, ix(k)] = -A
        S[row:row + n, ix(k + 1)] = I
        S[row:row + n, il(k + 1)] = BRBt
        row += n
    # (3) costate (adjoint) equations
    for k in range(N):
        S[row:row + n, ix(k)] = -Q
        S[row:row + n, il(k)] = I
        S[row:row + n, il(k + 1)] = -A.T
        row += n
    # (4) transversality
    S[row:row + n, ix(N)] = -PN
    S[row:row + n, il(N)] = I
    row += n
    assert row == dim, (row, dim)

    Scsc = S.tocsc()
    nnz = int(Scsc.nnz)

    if dim <= sparse_threshold:
        Sd = Scsc.toarray()
        cond_sys = float(np.linalg.cond(Sd))
        z = np.linalg.solve(Sd, rhs)
    else:
        cond_sys = float("nan")                   # too big for a dense cond
        z = sspla.spsolve(Scsc, rhs)
        try:                                      # cheap 1-norm estimate
            lu = sspla.splu(Scsc)
            est = sspla.onenormest(Scsc) * sspla.onenormest(
                sspla.LinearOperator(Scsc.shape,
                                     matvec=lu.solve,
                                     rmatvec=lambda v: lu.solve(v, "T")))
            cond_sys = float(est)
        except Exception:
            pass

    linsys_residual = float(np.max(np.abs(Scsc @ z - rhs)))

    X = np.array([z[ix(k)] for k in range(N + 1)])
    Lam = np.array([z[il(k)] for k in range(N + 1)])
    U = np.array([-(Rinv_Bt @ Lam[k + 1]) for k in range(N)])

    J = _finite_cost(Q, R, PN, X, U)
    return {
        "X": X, "U": U, "Lam": Lam, "J": J,
        "cond_sys": cond_sys,
        "pmp_residuals": _pmp_residuals(A, B, Q, R, PN, x0, X, U, Lam),
        "linsys_residual": linsys_residual,
        "dim": dim,
        "sparsity": nnz / float(dim * dim),
    }


# --------------------------------------------------- direct QP via KKT --
def solve_finite_lqr_direct_qp_kkt(A: ArrayLike, B: ArrayLike, Q: ArrayLike,
                                   R: ArrayLike, PN: ArrayLike, x0: ArrayLike,
                                   N: int) -> Dict[str, Any]:
    r"""Direct method -- **hand-written KKT system** of the sparse (multiple
    shooting / simultaneous) QP.

    Decision vector ``z = [x_0..x_N, u_0..u_{N-1}]``, problem

    .. math::
        \min_z \tfrac12 z^T H z \quad\text{s.t.}\quad C z = d,

    with ``H = blkdiag(Q,...,Q, PN, R,...,R)`` and ``C`` collecting
    ``x_0 = x_0^{given}`` and ``A x_k + B u_k - x_{k+1} = 0``.  The KKT system

    .. math::
        \begin{bmatrix} H & C^T \\ C & 0\end{bmatrix}
        \begin{bmatrix} z \\ y \end{bmatrix}
        = \begin{bmatrix} 0 \\ d \end{bmatrix}

    is solved directly.  Differentiating the Lagrangian shows the dynamics
    multipliers ``nu_k`` reproduce the PMP costate exactly:

    *   ``d/du_k``:  ``R u_k + B' nu_k = 0``            (stationarity)
    *   ``d/dx_k``:  ``nu_{k-1} = Q x_k + A' nu_k``      (adjoint)
    *   ``d/dx_N``:  ``nu_{N-1} = PN x_N``               (transversality)

    hence ``nu_k = lam_{k+1}`` -- asserted to machine precision in the
    self-check.

    Returns
    -------
    dict with keys ``X``, ``U``, ``Nu`` (N, n), ``J``, ``kkt_residual``,
    ``Lam`` (N+1, n, reconstructed), ``cond_kkt``, ``mu_init``.
    """
    A, B, Q, R, PN, x0, N, n, m = _prepare_finite(A, B, Q, R, PN, x0, N)

    nx = n * (N + 1)
    nu_ = m * N
    nz = nx + nu_
    nc = n * (N + 1)                              # init + N dynamics blocks

    def ix(k: int) -> slice:
        return slice(k * n, (k + 1) * n)

    def iu(k: int) -> slice:
        return slice(nx + k * m, nx + (k + 1) * m)

    H = np.zeros((nz, nz))
    for k in range(N):
        H[ix(k), ix(k)] = Q
    H[ix(N), ix(N)] = PN
    for k in range(N):
        H[iu(k), iu(k)] = R
    H = _sym(H)

    C = np.zeros((nc, nz))
    d = np.zeros(nc)
    I = np.eye(n)
    C[0:n, ix(0)] = I                             # multiplier: mu_init
    d[0:n] = x0
    for k in range(N):                            # multiplier: nu_k
        r0 = n * (k + 1)
        C[r0:r0 + n, ix(k)] = A
        C[r0:r0 + n, iu(k)] = B
        C[r0:r0 + n, ix(k + 1)] = -I

    KKT = np.block([[H, C.T],
                    [C, np.zeros((nc, nc))]])
    rhs = np.concatenate([np.zeros(nz), d])
    cond_kkt = float(np.linalg.cond(KKT))
    sol = np.linalg.solve(KKT, rhs)
    z, y = sol[:nz], sol[nz:]

    kkt_residual = float(np.max(np.abs(KKT @ sol - rhs)))

    X = np.array([z[ix(k)] for k in range(N + 1)])
    U = np.array([z[iu(k)] for k in range(N)])
    mu_init = y[0:n]
    Nu = np.array([y[n * (k + 1):n * (k + 2)] for k in range(N)])

    # nu_k == lam_{k+1}; the adjoint equation then supplies the missing lam_0.
    Lam = np.zeros((N + 1, n))
    Lam[1:] = Nu
    Lam[0] = Q @ X[0] + A.T @ Lam[1]

    J = _finite_cost(Q, R, PN, X, U)
    return {
        "X": X, "U": U, "Nu": Nu, "J": J,
        "kkt_residual": kkt_residual,
        "Lam": Lam,
        "cond_kkt": cond_kkt,
        "mu_init": mu_init,
        "pmp_residuals": _pmp_residuals(A, B, Q, R, PN, x0, X, U, Lam),
    }


# ------------------------------------------------ condensing machinery --
def condense_prediction(A: np.ndarray, B: np.ndarray, Q: np.ndarray,
                        R: np.ndarray, PN: np.ndarray, x0: np.ndarray,
                        N: int) -> Dict[str, Any]:
    r"""Eliminate the states: ``x_k = S_x^{(k)} x_0 + S_u^{(k)} U``.

    Yields the dense unconstrained QP in the stacked control
    ``U = [u_0; ...; u_{N-1}]``:

    .. math::
        J(U) = \tfrac12 U^T H U + f^T U + c .

    Returns a dict with ``H``, ``f``, ``c``, ``Sx`` (list of N+1 blocks),
    ``Su`` (list of N+1 blocks), plus the closures ``cost`` / ``grad`` /
    ``rollout``.
    """
    n, m = B.shape
    # Prediction blocks.
    Sx: List[np.ndarray] = [np.eye(n)]
    Su: List[np.ndarray] = [np.zeros((n, m * N))]
    for k in range(1, N + 1):
        Sx.append(A @ Sx[k - 1])
        blk = A @ Su[k - 1]
        blk[:, (k - 1) * m:k * m] += B
        Su.append(blk)

    H = np.zeros((m * N, m * N))
    f = np.zeros(m * N)
    c = 0.0
    for k in range(N):
        H += Su[k].T @ Q @ Su[k]
        f += Su[k].T @ Q @ (Sx[k] @ x0)
        c += float(x0 @ Sx[k].T @ Q @ Sx[k] @ x0)
    H += Su[N].T @ PN @ Su[N]
    f += Su[N].T @ PN @ (Sx[N] @ x0)
    c += float(x0 @ Sx[N].T @ PN @ Sx[N] @ x0)
    for k in range(N):
        H[k * m:(k + 1) * m, k * m:(k + 1) * m] += R
    H = _sym(H)
    c *= 0.5

    def cost(Uflat: np.ndarray) -> float:
        return float(0.5 * Uflat @ H @ Uflat + f @ Uflat + c)

    def grad(Uflat: np.ndarray) -> np.ndarray:
        return H @ Uflat + f

    def rollout(Uflat: np.ndarray) -> np.ndarray:
        U = np.asarray(Uflat, dtype=float).reshape(N, m)
        X = np.zeros((N + 1, n))
        X[0] = x0
        for k in range(N):
            X[k + 1] = A @ X[k] + B @ U[k]
        return X

    return {"H": H, "f": f, "c": c, "Sx": Sx, "Su": Su,
            "cost": cost, "grad": grad, "rollout": rollout,
            "cond_H": float(np.linalg.cond(H))}


# ------------------------------------------- direct QP via scipy.minimize --
def solve_finite_lqr_direct_qp_scipy(A: ArrayLike, B: ArrayLike, Q: ArrayLike,
                                     R: ArrayLike, PN: ArrayLike, x0: ArrayLike,
                                     N: int, method: str = "BFGS",
                                     tol: float = 1e-14,
                                     maxiter: int = 20000,
                                     U_init: Optional[ArrayLike] = None
                                     ) -> Dict[str, Any]:
    r"""Direct method -- condense to an unconstrained QP in ``U`` and hand it to
    a general-purpose **numerical optimiser**.

    This is the only track that is *not* exact linear algebra: it exercises the
    same objective through ``scipy.optimize.minimize`` (BFGS / L-BFGS-B /
    SLSQP) with the analytic gradient ``HU + f``.  Agreement is therefore
    limited by the optimiser's termination criteria (typically 1e-8..1e-12 in
    ``U``, much tighter in ``J`` since the objective is flat at the optimum),
    not by the formulation -- the self-check reports it against a separate,
    looser tolerance and says so explicitly.

    Returns
    -------
    dict with keys ``X``, ``U``, ``J``, plus ``success``, ``nit``, ``nfev``,
    ``grad_norm``, ``message``, ``elapsed_ms``, ``method``, ``cond_H``.
    """
    A, B, Q, R, PN, x0, N, n, m = _prepare_finite(A, B, Q, R, PN, x0, N)
    con = condense_prediction(A, B, Q, R, PN, x0, N)
    cost, grad = con["cost"], con["grad"]

    U0 = np.zeros(m * N) if U_init is None else _vec(U_init, m * N, "U_init")

    opts: Dict[str, Any] = {"maxiter": int(maxiter)}
    if method.upper() == "BFGS":
        opts["gtol"] = tol
    elif method.upper() == "L-BFGS-B":
        opts.update({"ftol": tol, "gtol": tol, "maxfun": int(maxiter) * 10,
                     "maxcor": max(20, m * N)})
    elif method.upper() == "SLSQP":
        opts["ftol"] = tol

    t0 = time.perf_counter()
    res = minimize(cost, U0, jac=grad, method=method, options=opts, tol=tol)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    Uflat = np.asarray(res.x, dtype=float)
    U = Uflat.reshape(N, m)
    X = con["rollout"](Uflat)
    J = _finite_cost(Q, R, PN, X, U)

    return {
        "X": X, "U": U, "J": J,
        "success": bool(res.success),
        "nit": int(getattr(res, "nit", -1)),
        "nfev": int(getattr(res, "nfev", -1)),
        "grad_norm": float(np.max(np.abs(grad(Uflat)))),
        "message": str(res.message),
        "elapsed_ms": float(elapsed_ms),
        "method": method,
        "cond_H": con["cond_H"],
        "J_condensed": cost(Uflat),
    }


# ======================================================================
# 5.  Constrained LQR / friction-cone MPC
# ======================================================================

def _expand_bound(bound: ArrayLike, Np: int, m: int, name: str) -> np.ndarray:
    """Broadcast a scalar / (m,) / (Np, m) bound to shape ``(Np, m)``."""
    b = np.asarray(bound, dtype=float)
    if b.ndim == 0:
        return np.full((Np, m), float(b))
    if b.ndim == 1:
        if b.size == m:
            return np.tile(b.reshape(1, m), (Np, 1))
        if b.size == Np and m == 1:
            return b.reshape(Np, 1)
        raise ValueError(f"{name} of length {b.size} matches neither "
                         f"m={m} nor Np={Np}")
    if b.shape == (Np, m):
        return b.astype(float)
    raise ValueError(f"{name} must broadcast to {(Np, m)}, got {b.shape}")


def _normalise_state_u_ineq(state_u_ineq, Np: int, n: int, m: int
                            ) -> List[Optional[Tuple[np.ndarray, np.ndarray,
                                                     np.ndarray]]]:
    """Normalise to a per-step list of ``(C_x, C_u, d)`` or ``None``.

    Accepted forms
    --------------
    * ``None``                                  -- no coupled constraints
    * ``(C_x, C_u, d)``                         -- same constraint every step
    * ``[(C_x, C_u, d), ...]`` of length ``Np`` -- time varying (entries may be
      ``None`` to skip a step)
    * ``{"C_x":..., "C_u":..., "d":...}``       -- dict form of the above
    """
    if state_u_ineq is None:
        return [None] * Np

    def one(item) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if item is None:
            return None
        if isinstance(item, dict):
            Cx, Cu, d = item["C_x"], item["C_u"], item["d"]
        else:
            Cx, Cu, d = item
        Cx = _mat(Cx, "C_x")
        Cu = _mat(Cu, "C_u")
        d = np.asarray(d, dtype=float).reshape(-1)
        if Cx.shape[1] != n:
            raise ValueError(f"C_x must have {n} columns, got {Cx.shape}")
        if Cu.shape[1] != m:
            raise ValueError(f"C_u must have {m} columns, got {Cu.shape}")
        if Cx.shape[0] != Cu.shape[0] or Cx.shape[0] != d.size:
            raise ValueError("C_x, C_u and d must have matching row counts: "
                             f"{Cx.shape[0]}, {Cu.shape[0]}, {d.size}")
        return Cx, Cu, d

    def is_bare_triple(obj) -> bool:
        """Distinguish a single ``(C_x, C_u, d)`` from a per-step list.

        The two readings only collide when ``Np == 3``.  They are still told
        apart unambiguously by the *type* of the first element: in a bare
        triple it is the numeric matrix ``C_x`` (2-D with ``n`` columns),
        whereas in a per-step list it is itself a triple / dict / ``None`` --
        never a bare numeric matrix.
        """
        if isinstance(obj, dict):
            return True
        if not isinstance(obj, (tuple, list)) or len(obj) != 3:
            return False
        first = obj[0]
        if first is None or isinstance(first, (dict, tuple, list)):
            return False
        try:
            arr = np.asarray(first, dtype=float)
        except (TypeError, ValueError):
            return False
        return arr.ndim == 2 and arr.shape[1] == n

    if is_bare_triple(state_u_ineq):
        return [one(state_u_ineq)] * Np
    if len(state_u_ineq) != Np:
        raise ValueError(
            "state_u_ineq must be None, a (C_x, C_u, d) triple, or a list of "
            f"{Np} such triples (one per prediction step); got a sequence of "
            f"length {len(state_u_ineq)}")
    return [one(it) for it in state_u_ineq]


def solve_constrained_mpc(A: ArrayLike, B: ArrayLike, Q: ArrayLike,
                          R: ArrayLike, Pf: ArrayLike, x0: ArrayLike, Np: int,
                          u_min: ArrayLike, u_max: ArrayLike,
                          state_u_ineq: Any = None,
                          U_init: Optional[ArrayLike] = None,
                          tol: float = 1e-12,
                          maxiter: int = 500) -> Dict[str, Any]:
    r"""Constrained finite-horizon MPC (condensed QP, SLSQP).

    Solves

    .. math::
        \min_{U} \tfrac12 \sum_{k=0}^{N_p-1}
            \bigl(x_k^T Q x_k + u_k^T R u_k\bigr)
            + \tfrac12 x_{N_p}^T P_f x_{N_p}

    subject to the input box ``u_min <= u_k <= u_max`` (scalar, per-channel, or
    per-step bounds) and optional coupled state-input inequalities

    .. math::
        C_x^{(k)} x_k + C_u^{(k)} u_k \le d^{(k)}, \qquad k = 0..N_p-1 .

    The coupled form is what expresses a **friction cone** on the stance foot.
    For the LIP the horizontal ground-reaction force is
    ``f_x = m w^2 (x - u)`` against a vertical ``f_z = m g``, so Coulomb
    friction ``|f_x| <= mu f_z`` reads

    .. math::
        \pm \omega^2 (x_k - u_k) \le \mu g
        \;\Longleftrightarrow\;
        C_x = \begin{bmatrix}\omega^2 & 0\\ -\omega^2 & 0\end{bmatrix},\;
        C_u = \begin{bmatrix}-\omega^2\\ \omega^2\end{bmatrix},\;
        d = \begin{bmatrix}\mu g\\ \mu g\end{bmatrix},

    i.e. a *state-dependent* bound on where the CoP may be placed -- exactly
    the constraint a box bound cannot capture.

    After condensing (``x_k = S_x^{(k)} x_0 + S_u^{(k)} U``) every coupled row
    becomes ``(C_x S_u^{(k)} + C_u E_k) U <= d^{(k)} - C_x S_x^{(k)} x_0``, and
    the whole thing is a dense convex QP handed to
    ``scipy.optimize.minimize(method="SLSQP", jac=..., tol=1e-12)``.
    Cross-validate the box-only case against :func:`solve_box_qp_pgd`.

    Returns
    -------
    dict with keys ``u0``, ``U_opt`` (Np, m), ``X_opt`` (Np+1, n), ``J_opt``,
    ``solve_time_ms``, ``success``, plus ``n_active``, ``max_violation``,
    ``message``, ``nit``, ``H``, ``f``, ``lb``, ``ub``, ``G``, ``h``.
    """
    A, B, Q, R, Pf, x0, Np, n, m = _prepare_finite(A, B, Q, R, Pf, x0, Np)

    con = condense_prediction(A, B, Q, R, Pf, x0, Np)
    H, f, cost, grad = con["H"], con["f"], con["cost"], con["grad"]
    Sx, Su = con["Sx"], con["Su"]

    lb = _expand_bound(u_min, Np, m, "u_min").reshape(-1)
    ub = _expand_bound(u_max, Np, m, "u_max").reshape(-1)
    if np.any(lb > ub + 1e-15):
        raise ValueError("u_min exceeds u_max in at least one entry")

    # Coupled state-input rows -> G U <= h
    ineqs = _normalise_state_u_ineq(state_u_ineq, Np, n, m)
    G_rows: List[np.ndarray] = []
    h_rows: List[np.ndarray] = []
    for k, item in enumerate(ineqs):
        if item is None:
            continue
        Cx, Cu, d = item
        Gk = Cx @ Su[k]
        Gk = Gk.copy()
        Gk[:, k * m:(k + 1) * m] += Cu
        G_rows.append(Gk)
        h_rows.append(d - Cx @ (Sx[k] @ x0))
    if G_rows:
        G = np.vstack(G_rows)
        h = np.concatenate(h_rows)
    else:
        G = np.zeros((0, m * Np))
        h = np.zeros(0)

    # Start from the clipped unconstrained solution: feasible w.r.t. the box and
    # usually close enough that SLSQP needs only a handful of QP subproblems.
    if U_init is None:
        try:
            U0 = np.clip(np.linalg.solve(H, -f), lb, ub)
        except np.linalg.LinAlgError:
            U0 = np.clip(np.zeros(m * Np), lb, ub)
    else:
        U0 = np.clip(_vec(U_init, m * Np, "U_init"), lb, ub)

    constraints = []
    if G.shape[0]:
        constraints.append({
            "type": "ineq",
            "fun": lambda U, G=G, h=h: h - G @ U,     # >= 0
            "jac": lambda U, G=G: -G,
        })

    t0 = time.perf_counter()
    res = minimize(cost, U0, jac=grad, method="SLSQP",
                   bounds=list(zip(lb, ub)),
                   constraints=constraints,
                   tol=tol,
                   options={"maxiter": int(maxiter), "ftol": tol})
    solve_time_ms = (time.perf_counter() - t0) * 1e3

    Uflat = np.asarray(res.x, dtype=float)
    U_opt = Uflat.reshape(Np, m)
    X_opt = con["rollout"](Uflat)
    J_opt = _finite_cost(Q, R, Pf, X_opt, U_opt)

    viol_box = float(np.max(np.concatenate([lb - Uflat, Uflat - ub,
                                            np.zeros(1)])))
    viol_gen = float(np.max(np.concatenate([G @ Uflat - h, np.zeros(1)]))) \
        if G.shape[0] else 0.0
    atol = 1e-8
    n_active = int(np.sum(np.abs(Uflat - lb) < atol)
                   + np.sum(np.abs(Uflat - ub) < atol))
    if G.shape[0]:
        n_active += int(np.sum(np.abs(G @ Uflat - h) < atol))

    return {
        "u0": U_opt[0].copy(),
        "U_opt": U_opt,
        "X_opt": X_opt,
        "J_opt": J_opt,
        "solve_time_ms": float(solve_time_ms),
        "success": bool(res.success),
        "n_active": n_active,
        "max_violation": max(viol_box, viol_gen),
        "violation_box": viol_box,
        "violation_coupled": viol_gen,
        "message": str(res.message),
        "nit": int(getattr(res, "nit", -1)),
        "H": H, "f": f, "lb": lb, "ub": ub, "G": G, "h": h,
        "J_condensed": cost(Uflat),
    }


def solve_box_qp_pgd(H: ArrayLike, f: ArrayLike, lb: ArrayLike, ub: ArrayLike,
                     max_iter: int = 200000, tol: float = 1e-12,
                     z0: Optional[ArrayLike] = None,
                     use_fista: bool = True, polish: bool = True,
                     polish_rounds: int = 60,
                     bnd_tol: float = 1e-9) -> Dict[str, Any]:
    r"""Hand-written projected-gradient / **FISTA** solver for a box QP.

    Minimises ``0.5 z'Hz + f'z`` over ``lb <= z <= ub`` with the accelerated
    projected gradient step

    .. math::
        z^{+} = \Pi_{[lb,ub]}\bigl(y - L^{-1}(H y + f)\bigr), \quad
        L = \lambda_{\max}(H),

    plus adaptive (function-value) restart, which recovers linear convergence on
    strongly convex problems.  Serves as an *independent* cross-check on the
    SLSQP result in :func:`solve_constrained_mpc` -- a completely different
    algorithm family, so agreement is meaningful evidence.

    Optimality is measured by the projected-gradient residual
    ``||z - Pi(z - (Hz+f))||_inf``, which vanishes exactly at a KKT point.

    Active-set polish
    -----------------
    First-order projected methods converge at ``O(1/k^2)`` and on a condensed
    MPC Hessian (``cond(H)`` easily 1e10+) they stall near 1e-5 -- far short of
    the accuracy needed to certify another solver.  What they *do* get right
    quickly is the **active set**.  So when ``polish=True`` the FISTA iterate is
    refined by a two-metric / projected-Newton step: indices sitting at a bound
    with the gradient pushing outward are clamped, and the remaining free block
    is solved **exactly**,

    .. math::
        H_{\mathcal{F}\mathcal{F}} z_{\mathcal F}
        = -\bigl(f_{\mathcal F}
          + H_{\mathcal{F}\mathcal{A}} z_{\mathcal A}\bigr),

    repeating until the active set repeats or the residual stops improving.  A
    polish round is accepted only if it strictly reduces the KKT residual, so
    the result is never worse than plain FISTA.  At a correctly identified
    active set this terminates at machine precision.

    Returns
    -------
    dict with keys ``z``, ``J``, ``n_iter``, ``kkt_residual``, ``converged``,
    ``elapsed_ms``, ``res_history``, ``L``, ``kkt_residual_fista``,
    ``n_polish``, ``n_active``.
    """
    H = _sym(_mat(H, "H"))
    f = _vec(f, H.shape[0], "f")
    d = H.shape[0]
    lb = _expand_bound(lb, d, 1, "lb").reshape(-1)
    ub = _expand_bound(ub, d, 1, "ub").reshape(-1)

    eigs = np.linalg.eigvalsh(H)
    L = float(max(eigs[-1], 1e-300))
    step = 1.0 / L

    def proj(v: np.ndarray) -> np.ndarray:
        return np.clip(v, lb, ub)

    def obj(v: np.ndarray) -> float:
        return float(0.5 * v @ H @ v + f @ v)

    z = proj(np.zeros(d) if z0 is None else _vec(z0, d, "z0"))
    y = z.copy()
    t = 1.0
    prev_obj = obj(z)

    res_history: List[float] = []
    converged = False
    t_start = time.perf_counter()
    n_iter = 0
    for i in range(1, int(max_iter) + 1):
        g = H @ y + f
        z_new = proj(y - step * g)

        # KKT / projected-gradient residual at the new iterate.
        gz = H @ z_new + f
        kkt = float(np.max(np.abs(z_new - proj(z_new - gz)))) if d else 0.0
        res_history.append(kkt)
        n_iter = i

        if use_fista:
            t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            cur_obj = obj(z_new)
            if cur_obj > prev_obj:                 # adaptive restart
                t_new = 1.0
                y = z_new.copy()
            else:
                y = z_new + ((t - 1.0) / t_new) * (z_new - z)
            prev_obj = cur_obj
            t = t_new
        else:
            y = z_new

        z = z_new
        if kkt <= tol:
            converged = True
            break

    def kkt_of(v: np.ndarray) -> float:
        gv = H @ v + f
        return float(np.max(np.abs(v - proj(v - gv)))) if d else 0.0

    kkt_fista = kkt_of(z)
    best_kkt = kkt_fista
    n_polish = 0

    if polish and d:
        seen: List[Tuple[bool, ...]] = []
        for _ in range(int(polish_rounds)):
            g = H @ z + f
            at_lo = z <= lb + bnd_tol
            at_hi = z >= ub - bnd_tol
            active = (at_lo & (g > 0.0)) | (at_hi & (g < 0.0))
            free = ~active

            key = tuple(bool(v) for v in active)
            if key in seen:
                break
            seen.append(key)

            z_try = z.copy()
            z_try[at_lo & active] = lb[at_lo & active]
            z_try[at_hi & active] = ub[at_hi & active]
            if np.any(free):
                Hff = H[np.ix_(free, free)]
                rhs = -(f[free] + H[np.ix_(free, active)] @ z_try[active])
                try:
                    zf = np.linalg.solve(Hff, rhs)
                except np.linalg.LinAlgError:
                    zf = np.linalg.lstsq(Hff, rhs, rcond=None)[0]
                z_try[free] = zf
            z_try = proj(z_try)

            new_kkt = kkt_of(z_try)
            if new_kkt < best_kkt:
                z, best_kkt = z_try, new_kkt
                n_polish += 1
                res_history.append(new_kkt)
                if best_kkt <= tol:
                    converged = True
                    break
            else:
                break

    elapsed_ms = (time.perf_counter() - t_start) * 1e3
    final_kkt = kkt_of(z)
    converged = converged or final_kkt <= tol

    at_bound = int(np.sum(np.abs(z - lb) < bnd_tol)
                   + np.sum(np.abs(z - ub) < bnd_tol)) if d else 0

    return {
        "z": z,
        "J": obj(z),
        "n_iter": n_iter,
        "kkt_residual": final_kkt,
        "kkt_residual_fista": kkt_fista,
        "n_polish": n_polish,
        "n_active": at_bound,
        "converged": bool(converged),
        "elapsed_ms": float(elapsed_ms),
        "res_history": np.asarray(res_history),
        "L": L,
    }


# ======================================================================
# 6.  Self-check
# ======================================================================

class _Checker:
    """Minimal PASS/FAIL ledger for the self-check."""

    def __init__(self) -> None:
        self.n_pass = 0
        self.failures: List[str] = []

    def check(self, name: str, value: float, tol: float,
              note: str = "") -> bool:
        ok = bool(np.isfinite(value)) and float(value) <= tol
        tag = "PASS" if ok else "FAIL"
        extra = f"   {note}" if note else ""
        print(f"    [{tag}] {name:<52s} {value:10.3e}  (tol {tol:.0e}){extra}")
        if ok:
            self.n_pass += 1
        else:
            self.failures.append(f"{name}: {value:.6e} > {tol:.0e}")
        return ok

    def check_true(self, name: str, ok: bool, note: str = "") -> bool:
        tag = "PASS" if ok else "FAIL"
        extra = f"   {note}" if note else ""
        print(f"    [{tag}] {name:<52s} {'':>10s}            {extra}")
        if ok:
            self.n_pass += 1
        else:
            self.failures.append(f"{name}: condition false")
        return bool(ok)

    def check_gt(self, name: str, value: float, threshold: float,
                 note: str = "") -> bool:
        ok = bool(np.isfinite(value)) and float(value) >= threshold
        tag = "PASS" if ok else "FAIL"
        extra = f"   {note}" if note else ""
        print(f"    [{tag}] {name:<52s} {value:10.3e}  (>= {threshold:.0e})"
              f"{extra}")
        if ok:
            self.n_pass += 1
        else:
            self.failures.append(f"{name}: {value:.6e} < {threshold:.0e}")
        return bool(ok)


def _hdr(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def _sub(title: str) -> None:
    print(f"\n  -- {title}")


def _main() -> int:
    np.set_printoptions(precision=6, suppress=False, linewidth=120)
    ck = _Checker()

    TOL_EXACT = 1e-12          # exact linear-algebra tracks
    TOL_NUMOPT = 1e-6          # general-purpose numerical optimiser tracks

    # ------------------------------------------------------------------
    _hdr("0.  Plant: LIP exact ZOH discretisation")
    Ts, z0 = 0.1, 0.8
    lip = lip_discrete_matrices(Ts, z0)
    omega = lip["omega"]
    Ad, Bd = lip["Ad"], lip["Bd"]
    Ac, Bc = lip["Ac"], lip["Bc"]
    a1, b1 = lip["a"], lip["b"]

    print(f"    Ts = {Ts} s,  z0 = {z0} m,  g = {lip['g']} m/s^2")
    print(f"    omega = sqrt(g/z0) = {omega:.12f} rad/s,  omega*Ts = "
          f"{omega * Ts:.12f}")
    print(f"    Ad =\n{Ad}")
    print(f"    Bd =\n{Bd}")
    print(f"    1-D reduction: a = cosh(wTs) = {a1:.12f},  "
          f"b = -w sinh(wTs) = {b1:.12f}")
    print(f"    u_neutral_coeff = tanh(wTs/2)/w = "
          f"{lip['u_neutral_coeff']:.12f}")

    _sub("closed form vs. augmented block matrix exponential")
    ck.check("||[Ad Bd] - expm([[Ac,Bc],[0,0]]Ts)||_max",
             lip["AdBd_expm_error"], TOL_EXACT)
    ck.check("det(Ad) - 1  (cosh^2 - sinh^2 = 1, symplectic)",
             abs(float(np.linalg.det(Ad)) - 1.0), TOL_EXACT)
    ck.check("a - Ad[0,0]", abs(a1 - Ad[0, 0]), TOL_EXACT)
    ck.check("b - Bd[1,0]", abs(b1 - Bd[1, 0]), TOL_EXACT)

    _sub("neutral foot placement is the fixed point of the 1-D map")
    # u = u_neutral_coeff * x  =>  x_{k+1} = (a + b*coeff) x_k = x_k
    fixed_pt_err = abs(a1 + b1 * lip["u_neutral_coeff"] - 1.0)
    ck.check("|a + b*u_neutral_coeff - 1|", fixed_pt_err, TOL_EXACT,
             "tanh(wT/2)/w == (1-a)/b")

    # ------------------------------------------------------------------
    _hdr("1.  Controllability Gramian")
    for N_g in (2, 5, 20):
        gr = controllability_gramian(Ad, Bd, N_g)
        print(f"    N = {N_g:2d}:  lam_min = {gr['lambda_min']:.6e}   "
              f"lam_max = {gr['lambda_max']:.6e}   "
              f"cond = {gr['cond_number']:.6e}   "
              f"det = {gr['det']:.6e}   rank(Cc) = {gr['rank_ctrl_matrix']}")
    gr = controllability_gramian(Ad, Bd, 20)
    ck.check_true("rank of controllability matrix == n = 2",
                  gr["rank_ctrl_matrix"] == 2)
    ck.check_gt("lambda_min(Wc) > 0  (reachable)", gr["lambda_min"], 1e-12)
    ck.check("Wc symmetry ||Wc - Wc'||_max",
             float(np.max(np.abs(gr["Wc"] - gr["Wc"].T))), TOL_EXACT)
    # Gramian must satisfy the Stein recursion W_{N+1} = B B' + A W_N A'
    g1 = controllability_gramian(Ad, Bd, 7)["Wc"]
    g2 = controllability_gramian(Ad, Bd, 8)["Wc"]
    ck.check("Stein recursion W8 = BB' + A W7 A'",
             float(np.max(np.abs(g2 - (Bd @ Bd.T + Ad @ g1 @ Ad.T)))),
             TOL_EXACT)

    # ------------------------------------------------------------------
    _hdr("2.  Case (a): small continuous-time CARE reference")
    Qc = np.diag([10.0, 1.0])
    Rc = np.array([[1.0]])
    care = care_scipy(Ac, Bc, Qc, Rc)
    print(f"    P_care =\n{care['P']}")
    print(f"    K_care = {care['K'].ravel()}")
    print(f"    closed-loop eigenvalues (continuous) = {care['eigvals']}")
    ck.check("CARE residual ||A'P+PA-PBR^-1B'P+Q||_F",
             care["care_residual"], 1e-10)
    ck.check_true("continuous closed loop is Hurwitz",
                  bool(np.all(np.real(care["eigvals"]) < 0)))

    # ------------------------------------------------------------------
    _hdr("3.  Multi-level DARE: analytical / VI / Kleinman-Newton / scipy")

    _sub("3a. scalar plant  x+ = a x + b u  (closed form available)")
    q1, r1 = 100.0, 1.0
    an = dare_analytical_1d(a1, b1, q1, r1)
    vi1 = dare_value_iteration(a1, b1, q1, r1)
    kn1 = dare_kleinman_newton(a1, b1, q1, r1)
    sp1 = dare_scipy(a1, b1, q1, r1)
    print(f"    a = {a1:.9f}  b = {b1:.9f}  q = {q1}  r = {r1}")
    print(f"    closed form : p = {an['p']:.15f}  K = {an['K']:.15f}  "
          f"lam_cl = {an['lam_cl']:.15f}")
    print(f"                  quadratic roots = "
          f"({an['roots'][0]:.9f}, {an['roots'][1]:.9f})  "
          f"(the negative root is the anti-stabilising branch)")
    print(f"    value iter  : p = {_scalar(vi1['P']):.15f}  "
          f"iters = {vi1['n_iter']:5d}  t = {vi1['elapsed_ms']:7.3f} ms")
    print(f"    Kleinman    : p = {_scalar(kn1['P']):.15f}  "
          f"iters = {kn1['n_iter']:5d}  t = {kn1['elapsed_ms']:7.3f} ms   "
          f"[K0 from {kn1['K0_source']}]")
    print(f"    scipy DARE  : p = {_scalar(sp1['P']):.15f}  "
          f"{'':>13s}  t = {sp1['elapsed_ms']:7.3f} ms")

    ck.check("|p_analytical - p_scipy|",
             abs(an["p"] - _scalar(sp1["P"])), TOL_EXACT)
    ck.check("|p_analytical - p_valueiter|",
             abs(an["p"] - _scalar(vi1["P"])), TOL_EXACT)
    ck.check("|p_analytical - p_kleinman|",
             abs(an["p"] - _scalar(kn1["P"])), TOL_EXACT)
    ck.check("|K_analytical  - K_kleinman|",
             abs(an["K"] - _scalar(kn1["K"])), TOL_EXACT)
    ck.check("|K_analytical  - K_valueiter|",
             abs(an["K"] - _scalar(vi1["K"])), TOL_EXACT)
    ck.check("analytical DARE residual", an["residual"], TOL_EXACT)
    ck.check_true("|lam_cl| < 1 (scalar closed loop stable)",
                  abs(an["lam_cl"]) < 1.0,
                  f"lam_cl = {an['lam_cl']:.6f}")

    _sub("3b. 2-D LIP plant  (no closed form -- three solvers must agree)")
    # R is chosen so that rho(A - BK*) ~ 0.5, i.e. the single-shooting
    # amplification rho(T) = 1/rho(A_cl) ~ 2 per step.  That puts the
    # exact-agreement horizon (N = 10, amplification ~1e3) and the breakdown
    # horizon (N = 30, amplification ~1e9) comfortably on opposite sides of
    # double precision -- see section 5.
    Q2 = np.diag([100.0, 1.0])
    R2 = np.array([[4.0]])
    vi2 = dare_value_iteration(Ad, Bd, Q2, R2)
    kn2 = dare_kleinman_newton(Ad, Bd, Q2, R2)
    sp2 = dare_scipy(Ad, Bd, Q2, R2)

    print(f"    value iteration : iters = {vi2['n_iter']:4d}   "
          f"t = {vi2['elapsed_ms']:8.3f} ms   "
          f"DARE res = {vi2['dare_residual']:.3e}   "
          f"converged = {vi2['converged']}")
    print(f"    Kleinman-Newton : iters = {kn2['n_iter']:4d}   "
          f"t = {kn2['elapsed_ms']:8.3f} ms   "
          f"DARE res = {kn2['dare_residual']:.3e}   "
          f"converged = {kn2['converged']}")
    print(f"    scipy DARE      : {'':>12s}   "
          f"t = {sp2['elapsed_ms']:8.3f} ms   "
          f"DARE res = {sp2['dare_residual']:.3e}")
    print(f"    P_scipy =\n{sp2['P']}")
    print(f"    K_scipy = {sp2['K'].ravel()}   "
          f"closed-loop eig = {sp2['eigvals']}")
    print(f"    VI       res_history tail = "
          f"{np.array2string(vi2['res_history'][-4:], precision=3)}"
          f"   (linear)")
    print(f"    Kleinman res_history      = "
          f"{np.array2string(kn2['res_history'], precision=3)}"
          f"   (quadratic)")

    ck.check("||P_valueiter - P_scipy||_F",
             float(np.linalg.norm(vi2["P"] - sp2["P"], "fro")), TOL_EXACT)
    ck.check("||P_kleinman  - P_scipy||_F",
             float(np.linalg.norm(kn2["P"] - sp2["P"], "fro")), TOL_EXACT)
    ck.check("||P_kleinman  - P_valueiter||_F",
             float(np.linalg.norm(kn2["P"] - vi2["P"], "fro")), TOL_EXACT)
    ck.check("||K_kleinman  - K_scipy||_F",
             float(np.linalg.norm(kn2["K"] - sp2["K"], "fro")), TOL_EXACT)
    ck.check("||K_valueiter - K_scipy||_F",
             float(np.linalg.norm(vi2["K"] - sp2["K"], "fro")), TOL_EXACT)
    ck.check("DARE residual of P_kleinman", kn2["dare_residual"], TOL_EXACT)
    ck.check("DARE residual of P_valueiter", vi2["dare_residual"], TOL_EXACT)
    ck.check("DARE residual of P_scipy", sp2["dare_residual"], TOL_EXACT)
    ck.check_true("Kleinman converged in far fewer iterations than VI",
                  kn2["n_iter"] < vi2["n_iter"],
                  f"{kn2['n_iter']} vs {vi2['n_iter']}")
    ck.check_true("discrete closed loop is Schur stable",
                  bool(np.max(np.abs(sp2["eigvals"])) < 1.0),
                  f"rho = {np.max(np.abs(sp2['eigvals'])):.6f}")
    ck.check_true("P is positive definite",
                  bool(np.all(np.linalg.eigvalsh(sp2["P"]) > 0)))

    _sub("3c. Bellman certificate  V(x) = x'Qx + u'Ru + V(Ax+Bu)")
    rng = np.random.default_rng(20261214)
    xs = rng.normal(size=(500, 2)) * np.array([0.3, 1.0])
    for label, sol in (("kleinman", kn2), ("valueiter", vi2),
                       ("scipy", sp2)):
        be = bellman_residual(Ad, Bd, Q2, R2, sol["P"], sol["K"], xs)
        ck.check(f"Bellman max relative residual [{label}]",
                 be["max_rel"], TOL_EXACT)

    _sub("3d. Kleinman-Newton with a user-supplied stabilising K0")
    K_seed = _initial_stabilizing_gain(Ad, Bd, Q2, R2)[0]
    kn2b = dare_kleinman_newton(Ad, Bd, Q2, R2, K0=K_seed)
    ck.check("||P(K0 given) - P_scipy||_F",
             float(np.linalg.norm(kn2b["P"] - sp2["P"], "fro")), TOL_EXACT)
    try:
        dare_kleinman_newton(Ad, Bd, Q2, R2, K0=np.zeros((1, 2)))
        ck.check_true("non-stabilising K0 is rejected", False)
    except ValueError:
        ck.check_true("non-stabilising K0 is rejected", True,
                      "K0 = 0 -> open-loop LIP is unstable")

    # ------------------------------------------------------------------
    _hdr("4.  Dual-track verification: indirect PMP vs direct QP vs DP")
    print("    cost convention:  J = 1/2 sum (x'Qx + u'Ru) + 1/2 x_N' PN x_N")

    PN = sp2["P"]                       # DARE terminal weight
    x0 = np.array([0.08, -0.35])        # 8 cm CoM offset, 0.35 m/s inward
    N_ref = 10
    print(f"    x0 = {x0},  N = {N_ref},  PN = P_dare  (terminal weight)")

    dp = solve_finite_lqr_dp(Ad, Bd, Q2, R2, PN, x0, N_ref)
    ss = solve_finite_lqr_pmp_single_shooting(Ad, Bd, Q2, R2, PN, x0, N_ref)
    ms = solve_finite_lqr_pmp_multiple_shooting(Ad, Bd, Q2, R2, PN, x0, N_ref)
    kkt = solve_finite_lqr_direct_qp_kkt(Ad, Bd, Q2, R2, PN, x0, N_ref)
    nlp = solve_finite_lqr_direct_qp_scipy(Ad, Bd, Q2, R2, PN, x0, N_ref,
                                           method="BFGS")

    print(f"\n    {'method':<34s} {'J':>20s} {'conditioning':>16s}")
    print(f"    {'-' * 34} {'-' * 20} {'-' * 16}")
    print(f"    {'DP / backward Riccati':<34s} {dp['J']:>20.15f} "
          f"{'--':>16s}")
    print(f"    {'PMP single shooting':<34s} {ss['J']:>20.15f} "
          f"{ss['cond_M']:>16.3e}")
    print(f"    {'PMP multiple shooting':<34s} {ms['J']:>20.15f} "
          f"{ms['cond_sys']:>16.3e}")
    print(f"    {'direct QP (hand-written KKT)':<34s} {kkt['J']:>20.15f} "
          f"{kkt['cond_kkt']:>16.3e}")
    print(f"    {'direct QP (scipy BFGS)':<34s} {nlp['J']:>20.15f} "
          f"{nlp['cond_H']:>16.3e}")
    print(f"\n    DP:  J = 1/2 x0' P_0 x0 = {dp['J_from_P']:.15f}")
    print(f"    u_0 (DP) = {dp['U'][0]},  u_0 (KKT) = {kkt['U'][0]}")
    print(f"    multiple shooting: dim = {ms['dim']}, "
          f"sparsity = {ms['sparsity'] * 100:.2f}% nonzero")
    print(f"    scipy BFGS: {nlp['nit']} iters, "
          f"||grad||_inf = {nlp['grad_norm']:.3e}, "
          f"success = {nlp['success']}")
    if not nlp["success"]:
        print(f"      (success=False is expected here: gtol was set to "
              f"{1e-14:.0e}, below what BFGS can certify in double")
        print(f"       precision, so it stops on 'precision loss'. The "
              f"attained gradient norm above is the")
        print(f"       meaningful figure -- scipy message: "
              f"{nlp['message']!r})")

    _sub("4a. internal consistency of the DP solution")
    ck.check("DP: J(trajectory) vs 1/2 x0'P_0 x0",
             abs(dp["J"] - dp["J_from_P"]), TOL_EXACT)
    ck.check("DP: max PMP first-order residual (absolute)",
             dp["pmp_residuals"]["max"], TOL_EXACT)
    ck.check("DP: max PMP first-order residual (relative)",
             dp["pmp_residuals"]["max_rel"], TOL_EXACT)

    _sub("4b. track-to-track agreement (exact linear algebra)")
    for label, sol in (("PMP single shooting", ss),
                       ("PMP multiple shooting", ms),
                       ("direct QP KKT", kkt)):
        ck.check(f"|J - J_DP|            [{label}]",
                 abs(sol["J"] - dp["J"]), TOL_EXACT)
        ck.check(f"||X - X_DP||_max      [{label}]",
                 float(np.max(np.abs(sol["X"] - dp["X"]))), TOL_EXACT)
        ck.check(f"||U - U_DP||_max      [{label}]",
                 float(np.max(np.abs(sol["U"] - dp["U"]))), TOL_EXACT)
        # Relative residual: the costate equation carries Q ~ 100, so an
        # absolute tolerance there would be a 1e2-times stricter test than on
        # the other conditions.  Both are printed; the relative one is checked.
        ck.check(f"max PMP residual (relative) [{label}]",
                 sol["pmp_residuals"]["max_rel"], TOL_EXACT,
                 f"abs = {sol['pmp_residuals']['max']:.2e}")
    ck.check("||Lam - Lam_DP||_max  [PMP single shooting]",
             float(np.max(np.abs(ss["Lam"] - dp["Lam"]))), TOL_EXACT)
    ck.check("||Lam - Lam_DP||_max  [PMP multiple shooting]",
             float(np.max(np.abs(ms["Lam"] - dp["Lam"]))), TOL_EXACT)
    ck.check("KKT system residual", kkt["kkt_residual"], TOL_EXACT)
    ck.check("multiple-shooting linear-system residual",
             ms["linsys_residual"], TOL_EXACT)

    _sub("4c. QP dynamics multipliers reproduce the PMP costate: nu_k = lam_{k+1}")
    ck.check("||Nu - Lam_DP[1:]||_max",
             float(np.max(np.abs(kkt["Nu"] - dp["Lam"][1:]))), TOL_EXACT)
    ck.check("||Lam_KKT - Lam_DP||_max  (incl. reconstructed lam_0)",
             float(np.max(np.abs(kkt["Lam"] - dp["Lam"]))), TOL_EXACT)
    ck.check("initial-condition multiplier mu = -lam_0",
             float(np.max(np.abs(kkt["mu_init"] + dp["Lam"][0]))), TOL_EXACT)
    print(f"      nu_0     = {kkt['Nu'][0]}")
    print(f"      lam_1^DP = {dp['Lam'][1]}")

    _sub("4d. direct QP through a general-purpose optimiser "
         "(looser tol by nature)")
    print(f"      NOTE: scipy.optimize.minimize terminates on its own "
          f"gradient/step criteria,")
    print(f"            so this track is checked at {TOL_NUMOPT:.0e}, not "
          f"{TOL_EXACT:.0e}. The formulation is")
    print(f"            identical -- only the solve is iterative.")
    ck.check("|J_scipyQP - J_DP| (relative)",
             abs(nlp["J"] - dp["J"]) / max(abs(dp["J"]), 1e-300),
             TOL_NUMOPT)
    ck.check("||U_scipyQP - U_DP||_max", float(np.max(np.abs(nlp["U"]
                                                             - dp["U"]))),
             TOL_NUMOPT)
    ck.check("||X_scipyQP - X_DP||_max", float(np.max(np.abs(nlp["X"]
                                                             - dp["X"]))),
             TOL_NUMOPT)

    _sub("4e. infinite-horizon consistency: P_0 -> P_dare as N grows")
    dp_long = solve_finite_lqr_dp(Ad, Bd, Q2, R2, np.zeros((2, 2)), x0, 400)
    ck.check("||P_0(N=400, PN=0) - P_dare||_F",
             float(np.linalg.norm(dp_long["P_seq"][0] - sp2["P"], "fro")),
             TOL_EXACT)
    dp_fix = solve_finite_lqr_dp(Ad, Bd, Q2, R2, sp2["P"], x0, 25)
    ck.check("PN = P_dare  =>  P_k == P_dare for all k (fixed point)",
             float(np.max(np.abs(dp_fix["P_seq"] - sp2["P"]))), TOL_EXACT)
    ck.check("PN = P_dare  =>  u_k == -K_dare x_k",
             float(np.max(np.abs(dp_fix["U"]
                                 + (sp2["K"] @ dp_fix["X"][:-1].T).T))),
             TOL_EXACT)

    # ------------------------------------------------------------------
    _hdr("5.  Shooting conditioning: single vs multiple shooting vs N")
    print("    Single shooting propagates z_{k+1} = T z_k.  T is symplectic-")
    print("    like: its spectrum is the reciprocal set {mu_i, 1/mu_i} with")
    print("    |mu_i| = 1/|lam_i(A_cl)|, so forming Phi = T^N amplifies by")
    print("    rho(T)^N and cond(Phi) ~ rho(A_cl)^(-2N).")
    print()
    print("    IMPORTANT: cond(M) -- the n x n shooting matrix alone -- does")
    print("    NOT blow up here, and the table below shows it oscillating at")
    print("    O(1e1..1e3).  Phi collapses onto the n-dimensional unstable")
    print("    invariant subspace, so both blocks of M pick up the SAME")
    print("    rho(T)^N factor and it cancels in the singular-value ratio.")
    print("    The accuracy is destroyed by cancellation inside Phi, so the")
    print("    faithful blow-up diagnostics are ||Phi|| and cond(Phi) -- note")
    print("    how err_U tracks eps*||Phi|| almost exactly.")
    mu_T = np.sort(np.abs(ss["T_eigvals"]))[::-1]
    print(f"\n    |eig(T)| = {np.array2string(mu_T, precision=6)}   "
          f"(reciprocal pair product = {mu_T[0] * mu_T[-1]:.12f})")
    print(f"    rho(A - B K_dare) = {np.max(np.abs(sp2['eigvals'])):.6f}  ->  "
          f"rho(T) = {ss['rho_T']:.6f} per step")

    print(f"\n    {'N':>4s} {'cond(M)':>10s} {'||Phi||':>11s} "
          f"{'cond(Phi)':>11s} {'eps*||Phi||':>12s} {'err_U single':>13s} "
          f"| {'cond(sys)':>10s} {'err_U multi':>12s} {'err_J multi':>12s}")
    print(f"    {'-' * 4} {'-' * 10} {'-' * 11} {'-' * 11} {'-' * 12} "
          f"{'-' * 13} | {'-' * 10} {'-' * 12} {'-' * 12}")
    sweep: List[Dict[str, Any]] = []
    for N_s in (5, 10, 15, 20, 25, 30, 40):
        d_s = solve_finite_lqr_dp(Ad, Bd, Q2, R2, PN, x0, N_s)
        s_s = solve_finite_lqr_pmp_single_shooting(Ad, Bd, Q2, R2, PN, x0, N_s)
        m_s = solve_finite_lqr_pmp_multiple_shooting(Ad, Bd, Q2, R2, PN, x0,
                                                     N_s)
        row = {
            "N": N_s,
            "cond_M": s_s["cond_M"],
            "growth": s_s["growth_factor"],
            "cond_Phi": s_s["cond_Phi"],
            "acc_est": s_s["accuracy_estimate"],
            "rho_T": s_s["rho_T"],
            "eU_s": float(np.max(np.abs(s_s["U"] - d_s["U"]))),
            "cond_sys": m_s["cond_sys"],
            "eU_m": float(np.max(np.abs(m_s["U"] - d_s["U"]))),
            "eJ_m": abs(m_s["J"] - d_s["J"]),
        }
        print(f"    {N_s:>4d} {row['cond_M']:>10.2e} {row['growth']:>11.3e} "
              f"{row['cond_Phi']:>11.3e} {row['acc_est']:>12.3e} "
              f"{row['eU_s']:>13.3e} | {row['cond_sys']:>10.2e} "
              f"{row['eU_m']:>12.3e} {row['eJ_m']:>12.3e}")
        sweep.append(row)

    by_N = {row["N"]: row for row in sweep}
    _sub("5a. single shooting breaks down at N = 30 (conditioning blow-up)")
    ck.check_gt("cond(Phi) at N = 30", by_N[30]["cond_Phi"], 1e14,
                "exponential blow-up")
    ck.check_gt("||Phi|| growth ratio N=30 / N=10",
                by_N[30]["growth"] / by_N[10]["growth"], 1e5,
                f"~rho(T)^20 = {by_N[30]['rho_T'] ** 20:.2e}"
                if "rho_T" in by_N[30] else "~rho(T)^20")
    ck.check_gt("cond(Phi) growth ratio N=30 / N=10",
                by_N[30]["cond_Phi"] / by_N[10]["cond_Phi"], 1e6)
    ck.check_true("single-shooting control error at N=30 exceeds 1e-12",
                  by_N[30]["eU_s"] > 1e-12,
                  f"err_U = {by_N[30]['eU_s']:.3e}")
    ck.check_true("err_U single is explained by eps*||Phi|| "
                  "(within 3 orders)",
                  by_N[30]["eU_s"] <= 1e3 * by_N[30]["acc_est"],
                  f"{by_N[30]['eU_s']:.2e} vs {by_N[30]['acc_est']:.2e}")
    ck.check_true("single-shooting error grows monotonically past N = 20",
                  by_N[40]["eU_s"] > by_N[30]["eU_s"] > by_N[20]["eU_s"])

    _sub("5b. multiple shooting stays accurate at every N -- including N = 30")
    for row in sweep:
        ck.check(f"multiple shooting ||U - U_DP||_max at N = {row['N']:<2d}",
                 row["eU_m"], TOL_EXACT)
    ck.check("multiple shooting |J - J_DP| at N = 30", by_N[30]["eJ_m"],
             TOL_EXACT)
    ck.check_true("cond(sys) of multiple shooting is flat in N",
                  by_N[40]["cond_sys"] / by_N[5]["cond_sys"] < 1e3,
                  f"ratio N=40/N=5 is "
                  f"{by_N[40]['cond_sys'] / by_N[5]['cond_sys']:.2f}")
    ck.check_true("at N=30 multiple shooting beats single by >= 6 orders",
                  by_N[30]["eU_s"] / max(by_N[30]["eU_m"], 1e-300) > 1e6,
                  f"{by_N[30]['eU_s']:.2e} vs {by_N[30]['eU_m']:.2e}")

    # ------------------------------------------------------------------
    _hdr("6.  Constrained MPC with a friction cone")

    Np_mpc = 14
    Q3 = np.diag([100.0, 1.0])
    R3 = np.array([[1.0]])
    sp_mpc = dare_scipy(Ad, Bd, Q3, R3)
    Pf = sp_mpc["P"]                # terminal weight consistent with (Q3, R3)
    x0_mpc = np.array([0.10, -0.55])
    u_box = 0.09                    # +-9 cm of CoP travel inside the foot
    con_mpc = condense_prediction(Ad, Bd, Q3, R3, Pf, x0_mpc, Np_mpc)
    print(f"    Np = {Np_mpc},  x0 = {x0_mpc},  Pf = P_dare(Q3, R3),  "
          f"cond(H) = {con_mpc['cond_H']:.3e}")

    _sub("6a. box-constrained MPC, cross-checked against hand-written FISTA")
    mpc_box = solve_constrained_mpc(Ad, Bd, Q3, R3, Pf, x0_mpc, Np_mpc,
                                    -u_box, u_box)
    pgd = solve_box_qp_pgd(mpc_box["H"], mpc_box["f"],
                           mpc_box["lb"], mpc_box["ub"], max_iter=20000)
    J_pgd = pgd["J"] + con_mpc["c"]
    print(f"    SLSQP : J = {mpc_box['J_opt']:.15f}   "
          f"u0 = {mpc_box['u0'][0]:+.9f}   "
          f"t = {mpc_box['solve_time_ms']:8.3f} ms   "
          f"active = {mpc_box['n_active']}   "
          f"success = {mpc_box['success']}")
    print(f"    FISTA : J = {J_pgd:.15f}   "
          f"u0 = {pgd['z'][0]:+.9f}   "
          f"t = {pgd['elapsed_ms']:8.3f} ms   "
          f"active = {pgd['n_active']}   "
          f"iters = {pgd['n_iter']} + {pgd['n_polish']} polish")
    print(f"    FISTA KKT residual: {pgd['kkt_residual_fista']:.3e} "
          f"(first order alone, {pgd['n_iter']} iters)  ->  "
          f"{pgd['kkt_residual']:.3e} (after active-set polish)")
    print(f"    U_opt = "
          f"{np.array2string(mpc_box['U_opt'].ravel(), precision=6)}")
    # After the polish, FISTA (KKT residual ~1e-12) is the *more* accurate of
    # the two, so this comparison is limited by SLSQP's own termination, not by
    # the cross-check: the iterates differ by ~1e-7 while the costs agree to
    # ~1e-12, which is exactly what a flat quadratic optimum looks like.
    ck.check("box MPC: SLSQP vs FISTA ||U||_max (SLSQP-limited)",
             float(np.max(np.abs(mpc_box["U_opt"].ravel() - pgd["z"]))), 1e-6)
    ck.check("box MPC: SLSQP vs FISTA |J| (flat optimum)",
             abs(mpc_box["J_opt"] - J_pgd), 1e-9)
    ck.check("box MPC: constraint violation", mpc_box["max_violation"], 1e-9)
    ck.check("FISTA+polish projected-gradient KKT residual",
             pgd["kkt_residual"], 1e-9)
    ck.check_true("active-set polish improved on plain FISTA",
                  pgd["kkt_residual"] < pgd["kkt_residual_fista"],
                  f"{pgd['kkt_residual_fista']:.2e} -> "
                  f"{pgd['kkt_residual']:.2e}")
    ck.check_true("FISTA+polish attains a cost no worse than SLSQP",
                  J_pgd <= mpc_box["J_opt"] + 1e-9,
                  f"{J_pgd:.12f} vs {mpc_box['J_opt']:.12f}")
    ck.check_true("box MPC saturates (the constraint is actually active)",
                  mpc_box["n_active"] > 0,
                  f"{mpc_box['n_active']} active bounds")
    ck.check_true("SLSQP reported success", mpc_box["success"],
                  mpc_box["message"])

    _sub("6b. unconstrained limit reproduces the LQR gain")
    mpc_free = solve_constrained_mpc(Ad, Bd, Q3, R3, Pf, x0_mpc, Np_mpc,
                                     -1e6, 1e6)
    dp_free = solve_finite_lqr_dp(Ad, Bd, Q3, R3, Pf, x0_mpc, Np_mpc)
    ck.check("wide bounds: |J_mpc - J_DP| (relative)",
             abs(mpc_free["J_opt"] - dp_free["J"]) / abs(dp_free["J"]),
             TOL_NUMOPT)
    ck.check("wide bounds: u0 equals -K_dare x0",
             abs(mpc_free["u0"][0] - _scalar(-(sp_mpc["K"] @ x0_mpc))),
             TOL_NUMOPT)

    _sub("6c. friction cone  |omega^2 (x - u)| <= mu g  (coupled state-input)")
    mu_fric = 0.17                  # deliberately slippery ground
    g = lip["g"]
    C_x = np.array([[omega ** 2, 0.0],
                    [-omega ** 2, 0.0]])
    C_u = np.array([[-omega ** 2],
                    [omega ** 2]])
    d_cone = np.array([mu_fric * g, mu_fric * g])
    print(f"    mu = {mu_fric},  mu*g = {mu_fric * g:.4f} m/s^2  "
          f"=> |x_k - u_k| <= {mu_fric * g / omega ** 2:.4f} m")
    mpc_cone = solve_constrained_mpc(Ad, Bd, Q3, R3, Pf, x0_mpc, Np_mpc,
                                     -u_box, u_box,
                                     state_u_ineq=(C_x, C_u, d_cone))
    print(f"    SLSQP : J = {mpc_cone['J_opt']:.15f}   "
          f"u0 = {mpc_cone['u0'][0]:+.9f}   "
          f"t = {mpc_cone['solve_time_ms']:.3f} ms   "
          f"active = {mpc_cone['n_active']}   "
          f"success = {mpc_cone['success']}")
    slack = d_cone[0] - np.array([
        abs(omega ** 2 * (mpc_cone["X_opt"][k, 0] - mpc_cone["U_opt"][k, 0]))
        for k in range(Np_mpc)])
    print(f"    cone slack per step (>=0 means inside the cone):\n"
          f"      {np.array2string(slack, precision=6)}")
    ck.check("friction-cone MPC: max constraint violation",
             mpc_cone["max_violation"], 1e-9)
    ck.check_true("friction-cone MPC reported success", mpc_cone["success"],
                  mpc_cone["message"])
    ck.check_true("the cone is binding (min slack within tolerance of 0)",
                  float(np.min(slack)) < 1e-6,
                  f"min slack = {np.min(slack):.3e}")
    ck.check_true("adding the cone cannot lower the optimal cost",
                  mpc_cone["J_opt"] >= mpc_box["J_opt"] - 1e-9,
                  f"J_cone = {mpc_cone['J_opt']:.9f} >= "
                  f"J_box = {mpc_box['J_opt']:.9f}")
    ck.check_true("box-only solution does violate the cone "
                  "(so the cone adds information)",
                  bool(np.max(np.abs(omega ** 2
                                     * (mpc_box["X_opt"][:Np_mpc, 0]
                                        - mpc_box["U_opt"][:, 0])))
                       > d_cone[0] + 1e-9))

    _sub("6d. time-varying bounds and a per-step cone list")
    lb_tv = np.linspace(-0.12, -0.04, Np_mpc).reshape(Np_mpc, 1)
    ub_tv = np.linspace(0.04, 0.12, Np_mpc).reshape(Np_mpc, 1)
    cone_list = [(C_x, C_u, d_cone * (1.0 + 0.05 * k)) for k in range(Np_mpc)]
    mpc_tv = solve_constrained_mpc(Ad, Bd, Q3, R3, Pf, x0_mpc, Np_mpc,
                                   lb_tv, ub_tv, state_u_ineq=cone_list)
    print(f"    SLSQP : J = {mpc_tv['J_opt']:.15f}   "
          f"u0 = {mpc_tv['u0'][0]:+.9f}   "
          f"active = {mpc_tv['n_active']}   "
          f"success = {mpc_tv['success']}")
    ck.check("time-varying MPC: max constraint violation",
             mpc_tv["max_violation"], 1e-9)
    ck.check_true("time-varying MPC reported success", mpc_tv["success"],
                  mpc_tv["message"])

    _sub("6e. closed-loop receding-horizon rollout")
    x = x0_mpc.copy()
    traj = [x.copy()]
    us = []
    for _ in range(30):
        r = solve_constrained_mpc(Ad, Bd, Q3, R3, Pf, x, Np_mpc,
                                  -u_box, u_box,
                                  state_u_ineq=(C_x, C_u, d_cone))
        if not r["success"]:
            break
        u = r["u0"]
        us.append(float(u[0]))
        x = Ad @ x + Bd @ u
        traj.append(x.copy())
    traj = np.array(traj)
    print(f"    steps = {len(us)},  "
          f"|x| : {np.linalg.norm(traj[0]):.6f} -> "
          f"{np.linalg.norm(traj[-1]):.6f}")
    print(f"    CoM position x_k = "
          f"{np.array2string(traj[:, 0], precision=4)}")
    ck.check_true("receding horizon completed all 30 steps", len(us) == 30)
    ck.check_true("receding horizon drives the state towards the origin",
                  float(np.linalg.norm(traj[-1]))
                  < 0.05 * float(np.linalg.norm(traj[0])),
                  f"{np.linalg.norm(traj[0]):.4f} -> "
                  f"{np.linalg.norm(traj[-1]):.4e}")
    ck.check_true("every applied input respects the box",
                  bool(np.all(np.abs(np.array(us)) <= u_box + 1e-9)))

    # ------------------------------------------------------------------
    _hdr("SUMMARY")
    total = ck.n_pass + len(ck.failures)
    print(f"    checks run    : {total}")
    print(f"    passed        : {ck.n_pass}")
    print(f"    failed        : {len(ck.failures)}")
    if ck.failures:
        print("\n    FAILURES")
        for msg in ck.failures:
            print(f"      - {msg}")
        print("\n    SELF-CHECK FAILED")
        return 1
    print("\n    Key results")
    print(f"      * four independent DARE solvers agree to "
          f"< {TOL_EXACT:.0e}")
    print(f"      * Kleinman-Newton: {kn2['n_iter']} iterations vs "
          f"{vi2['n_iter']} for value iteration (quadratic vs linear)")
    print(f"      * DP == single shooting == multiple shooting == KKT QP to "
          f"< {TOL_EXACT:.0e} at N = {N_ref}")
    print(f"      * QP multipliers nu_k == PMP costates lam_(k+1) exactly")
    print(f"      * single shooting at N = 30: cond(Phi) = "
          f"{by_N[30]['cond_Phi']:.2e}, ||Phi|| = {by_N[30]['growth']:.2e}"
          f"  =>  err_U = {by_N[30]['eU_s']:.1e}")
    print(f"        (cond(M) alone is only {by_N[30]['cond_M']:.2e} -- the "
          f"blow-up hides in Phi, not in M)")
    print(f"        multiple shooting at the same N: cond(sys) = "
          f"{by_N[30]['cond_sys']:.2e}, err_U = {by_N[30]['eU_m']:.1e}")
    print(f"      * friction-cone MPC feasible and binding; SLSQP and "
          f"hand-written FISTA agree")
    print("\n    ALL CHECKS PASSED -- 0 errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
