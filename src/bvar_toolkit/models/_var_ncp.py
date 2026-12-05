import numpy as np
from scipy.linalg import solve_triangular

from .._optim import fminbnd
from .._rng import as_rng
from .._struct import Struct
from ..ml import ncp
from ..priors import resid_var_ar4
from ..util import build_lags


def var_ncp(Y0, Y, p, lev=None, c1=None, c3=100, nsim=10000, omit=None, rng=None):
    """bvt.models.var_ncp - independent posterior draws of a VAR under the natural conjugate
    prior, with the shrinkage chosen by the marginal likelihood. Written for this toolkit.

      res = bvt.models.var_ncp(Y0, Y, p)
      res = bvt.models.var_ncp(Y0, Y, p, lev=[2, 3], c1=.04, nsim=0)

      Y0 : presample, at least max(p, 4) rows, same columns as Y
      Y  : T x n sample
      p  : lag length

      lev  : the variables in levels, counted from 0, whose own first lag has prior mean one;
             default none
      c1   : shrinkage of the lags; default the value that maximizes the marginal likelihood
             over [1e-3, 10]
      c3   : prior variance of the intercepts, default 100
      nsim : number of draws, default 10000; 0 returns no draws
      omit : rows of Y left out of the likelihood, counted from 0, such as the months of the
             pandemic; they still serve as lags of the rows after them, and the AR(4) fits for
             s2 use every row; default none
      rng  : None, an integer seed, a numpy.random.Generator or a bvt.Stream

      res.c1, res.lml : the shrinkage and the log marginal likelihood at it
      res.s2  : n residual variances of AR(4) fits (bvt.priors.resid_var_ar4)
      res.VA, res.B0 : k prior variances and k x n prior means of the coefficients on
                x_t = (1, y_{t-1}', ..., y_{t-p}')', k = 1 + n*p
      res.A   : nsim x k*n coefficients, each row a k x n matrix A.ravel(order='F')
      res.Sig : nsim x n x n error covariance matrices

    The prior is vec(A) | Sig ~ N(vec(B0), Sig kron diag(VA)) and Sig ~ IW(n + 2, diag(s2)),
    with prior variance c3 for the intercepts and c1/(l^2 s2(r)) for lag l of variable r. The
    draws are independent. res.A and res.Sig have the layout of bvt.forecast.predictive.

    See:
    Chan, J.C.C. (2027). Bayesian Macroeconometrics: Methods and Applications. Chapman &
    Hall/CRC.
    """
    Y0 = np.asarray(Y0, dtype=float)
    Y = np.asarray(Y, dtype=float)
    T, n = Y.shape
    p = int(p)
    if Y0.shape[1] != n:
        raise ValueError(f'Y0 has {Y0.shape[1]} columns and Y has {n}')
    if Y0.shape[0] < max(p, 4):
        raise ValueError(f'Y0 has {Y0.shape[0]} rows; the lags and the AR(4) fits need at least '
                         f'{max(p, 4)}')
    if not (np.all(np.isfinite(Y0)) and np.all(np.isfinite(Y))):
        raise ValueError('Y0 and Y contain NaN or Inf')
    lev = np.atleast_1d(np.asarray([] if lev is None else lev, dtype=int))
    if (not np.all((lev >= 0) & (lev < n)) or (c1 is not None and not (np.ndim(c1) == 0 and c1 > 0))
            or not (np.ndim(c3) == 0 and c3 > 0)
            or not (np.ndim(nsim) == 0 and nsim >= 0 and nsim == int(nsim))):
        raise ValueError('lev must index columns of Y, c1 and c3 must be positive and nsim a '
                         'nonnegative integer')
    omit = np.atleast_1d(np.asarray([] if omit is None else omit, dtype=int))
    if omit.size and not (np.all((omit >= 0) & (omit < T)) and np.unique(omit).size < T):
        raise ValueError('omit must index rows of Y and leave some')
    nsim = int(nsim)

    _, Z = build_lags(np.vstack([Y0[-p:], Y]), p)
    k = Z.shape[1]
    s2 = resid_var_ar4(Y0, Y)
    keep = np.ones(T, dtype=bool)
    keep[omit] = False
    Y, Z = Y[keep], Z[keep]
    T = Y.shape[0]
    if c1 is None:
        lc, f = fminbnd(lambda lc: -_ncp_lml(Y, Z, p, lev, np.exp(lc), c3, s2), np.log(1e-3),
                        np.log(10))
        c1, lml = np.exp(lc), -f
    else:
        lml = _ncp_lml(Y, Z, p, lev, c1, c3, s2)
    VA, B0 = _ncp_prior(p, n, lev, c1, c3, s2)

    A = np.zeros((nsim, k * n))
    Sig = np.zeros((nsim, n, n))
    if nsim > 0:
        r = as_rng(rng)
        _, Bhat, K, Shat = ncp(Y, Z, VA, n + 2, np.diag(s2), B0)
        C = np.linalg.cholesky(K)
        for i in range(nsim):
            Sigr = r.iwishrnd(Shat, n + 2 + T)
            Ar = Bhat + solve_triangular(C, r.randn(k, n), lower=True, trans='T') \
                @ np.linalg.cholesky(Sigr).T
            A[i] = Ar.ravel(order='F')
            Sig[i] = Sigr
    return Struct(c1=c1, lml=lml, s2=s2, VA=VA, B0=B0, A=A, Sig=Sig)


def _ncp_prior(p, n, lev, c1, c3, s2):
    """The prior variances VA and means B0 of the coefficients on x_t: a mean of one on the own
    first lag of the variables lev, zero elsewhere."""
    VA = np.concatenate([[c3], np.kron(1 / np.arange(1, p + 1)**2, c1 / s2)])
    B0 = np.zeros((1 + n * p, n))
    B0[1 + lev, lev] = 1
    return VA, B0


def _ncp_lml(Y, Z, p, lev, c1, c3, s2):
    """The log marginal likelihood at c1."""
    n = Y.shape[1]
    VA, B0 = _ncp_prior(p, n, lev, c1, c3, s2)
    return ncp(Y, Z, VA, n + 2, np.diag(s2), B0)[0]
