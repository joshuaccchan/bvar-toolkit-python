import numpy as np

from ..util import build_lags


def hist_decomp(Yfull, A, L):
    """bvt.structural.hist_decomp - historical decomposition: each variable's sample path split
    into the contribution of each structural shock and a base path from the intercepts and the
    initial values. Written for this toolkit.

      contrib, base, shocks = bvt.structural.hist_decomp(Yfull, A, L)

      Yfull   : T0 x n data; the first p rows are the initial values
      A       : k x n coefficients, intercepts first, then the lag-1 block, ..., the lag-p block,
                with k = 1 + n*p (the layout of bvt.util.build_lags)
      L       : n x n impact matrix with L @ L.T the error covariance, or n x n x T with one
                impact matrix per period, as in a VAR with stochastic volatility
      contrib : T x n x n with T = T0 - p; contrib[t, i, j] is the contribution of shock j to
                variable i in period t
      base    : T x n path of the VAR from the initial values with every shock set to zero
      shocks  : T x n structural shocks, inv(L) @ u_t for the residuals u_t

    The pieces add up to the data: Yfull[p:] = base + contrib.sum(axis=2), up to rounding. The
    contribution of shock j runs the VAR without intercepts from zero initial values, driven by
    shock j alone, so it equals the sum over s of the response at horizon s times the shock in
    period t - s.
    """
    Yfull = np.asarray(Yfull, dtype=float)
    A = np.asarray(A, dtype=float)
    L = np.asarray(L, dtype=float)
    k, n = A.shape
    p = (k - 1) / n
    if p < 1 or p != round(p):
        raise ValueError(f'A must have 1 + n*p rows for its n = {n} columns')
    p = int(p)
    Y, Z = build_lags(Yfull, p)
    T = Y.shape[0]
    L3 = L[:, :, None] if L.ndim == 2 else L
    if L3.ndim != 3 or L3.shape[:2] != (n, n) or L3.shape[2] not in (1, T):
        raise ValueError(f'L must be n x n or n x n x T, with n = {n} and T = {T}')
    U = Y - Z @ A                                  # reduced-form residuals
    shocks = np.zeros((T, n))
    X = np.zeros((n, n, p + T))                    # X[:, j, p+t]: contribution of shock j in period t
    for t in range(T):
        Lt = L3[:, :, min(t, L3.shape[2] - 1)]
        shocks[t] = np.linalg.solve(Lt, U[t])
        x = Lt * shocks[t]                         # column j: L[:, j] times shock j
        for lag in range(1, p + 1):
            x = x + A[1 + (lag - 1) * n:1 + lag * n].T @ X[:, :, p + t - lag]
        X[:, :, p + t] = x
    contrib = np.transpose(X[:, :, p:], (2, 0, 1))
    Yb = np.vstack([Yfull[:p], np.zeros((T, n))])  # the base path: every shock at zero
    for t in range(p, p + T):
        Yb[t] = np.concatenate([[1.0], Yb[t - p:t][::-1].ravel()]) @ A
    base = Yb[p:]
    return contrib, base, shocks
