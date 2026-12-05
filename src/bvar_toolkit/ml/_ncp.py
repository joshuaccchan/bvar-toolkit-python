import numpy as np
from scipy.linalg import solve

from ..util import ldet, mgammaln


def ncp(Y, X, VA, nu0, S0, B0=None):
    """bvt.ml.ncp - log marginal likelihood of the multivariate regression Y = X B + E under the
    natural conjugate prior, in closed form, and the posterior. Written for this toolkit.

      lml, Bhat, K, Shat = bvt.ml.ncp(Y, X, VA, nu0, S0)
      lml, Bhat, K, Shat = bvt.ml.ncp(Y, X, VA, nu0, S0, B0)

      Y    : T x n observations; a VAR has the rows y_t'
      X    : T x k regressors; a VAR has the rows (1, y_{t-1}', ..., y_{t-p}') of
             bvt.util.build_lags
      VA   : k prior variances, positive: vec(B) | Sig ~ N(vec(B0), Sig kron diag(VA))
      nu0  : prior degrees of freedom, Sig ~ IW(nu0, S0), with nu0 > n - 1
      S0   : n x n prior scale matrix, positive definite
      B0   : k x n prior mean, default zeros
      lml  : the log marginal likelihood
      Bhat, K, Shat : the posterior, vec(B) | Sig, Y ~ N(vec(Bhat), Sig kron inv(K)) and
             Sig | Y ~ IW(nu0 + T, Shat)

    See:
    Chan, J.C.C. (2027). Bayesian Macroeconometrics: Methods and Applications. Chapman &
    Hall/CRC.
    """
    Y = np.asarray(Y, dtype=float)
    X = np.asarray(X, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    T, n = Y.shape
    k = X.shape[1]
    if X.shape[0] != T:
        raise ValueError(f'X has {X.shape[0]} rows and Y has {T}')
    VA = np.asarray(VA, dtype=float).ravel()
    if VA.size != k or np.any(VA <= 0):
        raise ValueError(f'VA must contain {k} positive prior variances')
    S0 = np.atleast_2d(np.asarray(S0, dtype=float))
    if S0.shape != (n, n) or not (np.ndim(nu0) == 0 and nu0 > n - 1):
        raise ValueError(f'S0 must be {n} x {n} and nu0 greater than {n - 1}')
    if B0 is None:
        B0 = np.zeros((k, n))
    else:
        B0 = np.asarray(B0, dtype=float)
        if B0.ndim == 1 and n == 1:
            B0 = B0[:, None]
        if B0.shape != (k, n):
            raise ValueError(f'B0 must be {k} x {n}')
    K = np.diag(1 / VA) + X.T @ X
    Bhat = solve(K, B0 / VA[:, None] + X.T @ Y, assume_a='pos')
    E = Y - X @ Bhat
    D = Bhat - B0
    Shat = S0 + E.T @ E + D.T @ (D / VA[:, None])  # S0 + Y'Y + B0'diag(1/VA)B0 - Bhat'K Bhat, stably
    Shat = (Shat + Shat.T) / 2
    lml = (-n * T / 2 * np.log(np.pi) - n / 2 * (np.sum(np.log(VA)) + ldet(K))
           + nu0 / 2 * ldet(S0) - (nu0 + T) / 2 * ldet(Shat)
           + mgammaln(n, (nu0 + T) / 2) - mgammaln(n, nu0 / 2))
    return lml, Bhat, K, Shat
