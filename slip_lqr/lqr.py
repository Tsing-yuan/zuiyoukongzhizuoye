"""离散 LQ 工具：手写 Riccati 递推/迭代、标量闭式解、批量 QP、离散 PMP 打靶、
N 步提升（采样周期 Ts = N*T*）与可控性 Gramian。全部只依赖 numpy，
工具箱对照（scipy / python-control / CasADi）放在 scripts/ 中单独调用。"""
import numpy as np


# ---------------------------------------------------------------- 无限时域
def dare_scalar_closed(a, b, q, r, s=0.0):
    """标量 DARE 的闭式正根：b^2 p^2 + (r(1-a^2) - q b^2 + 2 a b s) p - (q r - s^2) = 0 的推广形式。
    含交叉项 s 时先做变换 a' = a - b s / r, q' = q - s^2 / r。"""
    a2 = a - b * s / r
    q2 = q - s * s / r
    B = r * (1.0 - a2 * a2) - q2 * b * b
    p = (-B + np.sqrt(B * B + 4.0 * b * b * q2 * r)) / (2.0 * b * b)
    K = (a * b * p + s) / (r + b * b * p)
    return p, K


def dare_iterate(A, B, Q, R, S=None, tol=1e-14, maxit=100000):
    """手写 Riccati 迭代（值迭代），返回 P、K、迭代次数。"""
    A, B, Q, R = map(np.atleast_2d, (A, B, Q, R))
    S = np.zeros((A.shape[0], B.shape[1])) if S is None else np.atleast_2d(S)
    P = Q.copy()
    for it in range(1, maxit + 1):
        G = R + B.T @ P @ B
        K = np.linalg.solve(G, B.T @ P @ A + S.T)
        Pn = Q + A.T @ P @ A - (A.T @ P @ B + S) @ K
        Pn = 0.5 * (Pn + Pn.T)
        if np.max(np.abs(Pn - P)) <= tol * max(1.0, np.max(np.abs(Pn))):
            P = Pn
            break
        P = Pn
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A + S.T)
    return P, K, it


def dare_residual(A, B, Q, R, P, S=None):
    A, B, Q, R, P = map(np.atleast_2d, (A, B, Q, R, P))
    S = np.zeros((A.shape[0], B.shape[1])) if S is None else np.atleast_2d(S)
    G = R + B.T @ P @ B
    return Q + A.T @ P @ A - (A.T @ P @ B + S) @ np.linalg.solve(G, B.T @ P @ A + S.T) - P


# ---------------------------------------------------------------- 有限时域（给定落脚时刻 / 固定步数 N）
def riccati_finite(a, b, q, r, pf, N):
    """标量 Riccati 逆向递推 p_N = pf，返回 p_0..p_N 与 K_0..K_{N-1}。"""
    p = np.zeros(N + 1); K = np.zeros(N)
    p[N] = pf
    for k in range(N - 1, -1, -1):
        K[k] = a * b * p[k + 1] / (r + b * b * p[k + 1])
        p[k] = q + a * a * r * p[k + 1] / (r + b * b * p[k + 1])
    return p, K


def riccati_closed_form(a, b, q, r, pf, N):
    """标量 Riccati 差分方程是分式线性映射 p -> (alpha p + q r)/(b^2 p + r)，
    用 2x2 矩阵 M 的特征分解给出闭式解 p_k = [M^{N-k} (pf,1)^T]_1 / [.]_2。"""
    M = np.array([[q * b * b + a * a * r, q * r], [b * b, r]])
    tr, det = np.trace(M), a * a * r * r
    disc = np.sqrt(tr * tr - 4.0 * det)
    mu1, mu2 = (tr + disc) / 2.0, (tr - disc) / 2.0
    V = np.array([[mu1 - r, mu2 - r], [b * b, b * b]])        # 特征向量 (mu - r, b^2)
    c = np.linalg.solve(V, np.array([pf, 1.0]))
    n = N - np.arange(N + 1)
    # 以 mu1^n 归一化避免溢出
    rho = (mu2 / mu1) ** n
    num = c[0] * V[0, 0] + c[1] * V[0, 1] * rho
    den = c[0] * V[1, 0] + c[1] * V[1, 1] * rho
    p = num / den
    K = a * b * p[1:] / (r + b * b * p[1:])
    return p, K, (mu1, mu2)


def batch_qp(a, b, q, r, pf, N, x0):
    """直接法：消去状态后的凝聚 QP（单步打靶）。返回 u*、x*、Hessian。"""
    Phi = np.array([a ** k for k in range(N + 1)])                 # x = Phi x0 + G u
    G = np.zeros((N + 1, N))
    for k in range(1, N + 1):
        for j in range(k):
            G[k, j] = a ** (k - 1 - j) * b
    W = np.diag([q] * N + [pf])
    H = G.T @ W @ G + r * np.eye(N)
    f = G.T @ W @ Phi * x0
    L = np.linalg.cholesky(H)                                      # 手写求解：Cholesky
    u = -np.linalg.solve(L.T, np.linalg.solve(L, f))
    x = Phi * x0 + G @ u
    return u, x, H


def pmp_shooting(a, b, q, r, pf, N, x0, direction="backward"):
    """间接法：离散 PMP 必要条件
        x_{k+1} = a x_k + b u_k,  lambda_k = q x_k + a lambda_{k+1},
        r u_k + b lambda_{k+1} = 0,  lambda_N = pf x_N（横截条件）
    direction='forward'：以 lambda_0 为打靶变量正向递推，残差 lambda_N - pf x_N；
    direction='backward'：以 x_N 为打靶变量，由横截条件 lambda_N = pf x_N 逆向递推，残差 x_0 - x0。
    问题是线性的，两次试射即得解；但正向打靶对 lambda_0 的灵敏度约 (mu1/mu2)^N，N 稍大即失去精度。"""
    def fwd(l0):
        x = np.zeros(N + 1); lam = np.zeros(N + 1); u = np.zeros(N)
        x[0], lam[0] = x0, l0
        for k in range(N):
            lam[k + 1] = (lam[k] - q * x[k]) / a
            u[k] = -b * lam[k + 1] / r
            x[k + 1] = a * x[k] + b * u[k]
        return lam[N] - pf * x[N], x, lam, u

    def bwd(xN):
        x = np.zeros(N + 1); lam = np.zeros(N + 1); u = np.zeros(N)
        x[N], lam[N] = xN, pf * xN
        for k in range(N - 1, -1, -1):
            u[k] = -b * lam[k + 1] / r
            x[k] = (x[k + 1] - b * u[k]) / a
            lam[k] = q * x[k] + a * lam[k + 1]
        return x[0] - x0, x, lam, u
    fn = fwd if direction == "forward" else bwd
    r0, *_ = fn(0.0)
    r1, *_ = fn(1.0)
    z = -r0 / (r1 - r0)
    res, x, lam, u = fn(z)
    if direction == "backward":
        res = lam[N] - pf * x[N]
    return u, x, lam, res, abs(r1 - r0)


# ---------------------------------------------------------------- 采样周期 Ts = N T*（N 步更新一次）
def lift(a, b, q, r, N, hold="zoh"):
    """N 步提升：hold='zoh' 表示落脚量保持 N 步；'impulse' 表示只在更新步修正、其余步取标称值。
    同时计算包含步间状态的等价代价（物理时间可比）：
        sum_{i=0}^{N-1} [q x_{kN+i}^2 + r u_{kN+i}^2] = Q_N x^2 + 2 S_N x u + R_N u^2"""
    alpha = np.array([a ** i for i in range(N)])
    if hold == "zoh":
        beta = np.array([b * sum(a ** j for j in range(i)) for i in range(N)])
        aN, bN = a ** N, b * sum(a ** j for j in range(N))
        Ru = N * r
    else:
        beta = np.array([0.0] + [a ** (i - 1) * b for i in range(1, N)])
        aN, bN = a ** N, a ** (N - 1) * b
        Ru = r
    QN = q * np.sum(alpha ** 2)
    SN = q * np.sum(alpha * beta)
    RN = q * np.sum(beta ** 2) + Ru
    return aN, bN, QN, SN, RN


def gramian(A, B, M):
    """离散可控性 Gramian W_M = sum_{j=0}^{M-1} A^j B B^T (A^T)^j。"""
    A, B = np.atleast_2d(A), np.atleast_2d(B)
    W = np.zeros((A.shape[0], A.shape[0]))
    Aj = np.eye(A.shape[0])
    for _ in range(M):
        W += Aj @ B @ B.T @ Aj.T
        Aj = A @ Aj
    return W
