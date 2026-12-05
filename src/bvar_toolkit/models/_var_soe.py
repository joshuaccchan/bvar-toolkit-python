import numpy as np
from scipy.linalg import solve_triangular

from .._optim import fminbnd
from .._rng import as_rng
from .._struct import Struct
from ..ml import ncp
from ..priors import resid_var_ar4
from ..util import build_lags, soe_reduced_form


def var_soe(Y0, Y, p, nf, lev=None, c1=None, c3=100, nsim=10000, rng=None):
    """bvt.models.var_soe - posterior draws of a VAR for a small open economy, in which the
    domestic variables do not enter the foreign equations (block exogeneity). Each block has a
    natural conjugate prior, and the draws come block by block. Written for this toolkit.

      res = bvt.models.var_soe(Y0, Y, p, nf)
      res = bvt.models.var_soe(Y0, Y, p, nf, lev=[2, 3, 6], c1=.04, nsim=0)

      Y0 : presample, at least max(p, 4) rows, same columns as Y
      Y  : T x n sample, the nf foreign variables first
      p  : lag length
      nf : number of foreign variables

      lev  : the variables in levels, counted from 0, whose own first lag has prior mean one;
             default none
      c1   : shrinkage of the lags; default the value that maximizes the marginal likelihood
             over [1e-3, 10]
      c3   : prior variance of the intercepts, default 100
      nsim : number of draws, default 10000; 0 returns no draws
      rng  : None, an integer seed, a numpy.random.Generator or a bvt.Stream

      res.c1, res.lml : the shrinkage and the log marginal likelihood at it
      res.s2  : n residual variances of AR(4) fits (bvt.priors.resid_var_ar4)
      res.VA, res.B0 : k prior variances and k x n prior means of the coefficients on
                x_t = (1, y_{t-1}', ..., y_{t-p}')', k = 1 + n*p
      res.A   : nsim x k*n reduced-form coefficients, each row a k x n matrix
                A.ravel(order='F')
      res.Sig : nsim x n x n reduced-form error covariance matrices

    The prior variance is c3 for the intercepts and c1/(l^2 s2(r)) for lag l of variable r. The
    domestic block also has the current foreign variables, with prior variances 1/s2(r). The
    error covariance matrices are IW(nf + 2, diag(s2[:nf])) for the foreign block and
    IW(n + 2, diag(s2[nf:])) for the domestic block, which gives the reduced-form error
    covariance matrix the prior IW(n + 2, diag(s2)) of an unrestricted VAR (Chan, 2022). The
    draws are independent. res.A and res.Sig have the layout of bvt.forecast.predictive.

    See:
    Cushman, D.O. and Zha, T. (1997). Identifying Monetary Policy in a Small Open Economy under
    Flexible Exchange Rates, Journal of Monetary Economics, 39(3): 433-448.
    Zha, T. (1999). Block Recursion and Structural Vector Autoregressions, Journal of
    Econometrics, 90(2): 291-316.
    Chan, J.C.C. (2022). Asymmetric Conjugate Priors for Large Bayesian VARs, Quantitative
    Economics, 13(3): 1145-1169.
    """
    Y0 = np.asarray(Y0, dtype=float)
    Y = np.asarray(Y, dtype=float)
    T, n = Y.shape
    p = int(p)
    if not (np.ndim(nf) == 0 and 1 <= nf < n and nf == int(nf)):
        raise ValueError(f'nf must be an integer from 1 to {n - 1}')
    nf = int(nf)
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
    nsim = int(nsim)

    nd = n - nf
    _, Z = build_lags(np.vstack([Y0[-p:], Y]), p)
    k = Z.shape[1]
    iff = _foreign_rows(nf, n, p)            # the intercept and the foreign lags in x_t
    s2 = resid_var_ar4(Y0, Y)
    if c1 is None:
        lc, f = fminbnd(lambda lc: -_soe_lml(Y, Z, nf, lev, np.exp(lc), c3, s2), np.log(1e-3),
                        np.log(10))
        c1, lml = np.exp(lc), -f
    else:
        lml = _soe_lml(Y, Z, nf, lev, c1, c3, s2)
    VA, B0 = _soe_prior(p, n, lev, c1, c3, s2)

    A = np.zeros((nsim, k * n))
    Sig = np.zeros((nsim, n, n))
    if nsim > 0:
        r = as_rng(rng)
        _, Bf, Kf, Sf = ncp(Y[:, :nf], Z[:, iff], VA[iff], nf + 2, np.diag(s2[:nf]),
                            B0[np.ix_(iff, np.arange(nf))])
        _, Bd, Kd, Sd = ncp(Y[:, nf:], np.hstack([Z, Y[:, :nf]]),
                            np.concatenate([VA, 1 / s2[:nf]]), n + 2, np.diag(s2[nf:]),
                            np.vstack([B0[:, nf:], np.zeros((nf, nd))]))
        Cf = np.linalg.cholesky(Kf)
        Cd = np.linalg.cholesky(Kd)
        for i in range(nsim):
            Sfr = r.iwishrnd(Sf, nf + 2 + T)                     # the foreign block
            Bfr = Bf + solve_triangular(Cf, r.randn(iff.size, nf), lower=True, trans='T') \
                @ np.linalg.cholesky(Sfr).T
            Omr = r.iwishrnd(Sd, n + 2 + T)                      # the domestic block, independent
            Bdr = Bd + solve_triangular(Cd, r.randn(k + nf, nd), lower=True, trans='T') \
                @ np.linalg.cholesky(Omr).T
            Ar, Sigr = soe_reduced_form(Bfr, Bdr, Sfr, Omr)
            A[i] = Ar.ravel(order='F')
            Sig[i] = Sigr
    return Struct(c1=c1, lml=lml, s2=s2, VA=VA, B0=B0, A=A, Sig=Sig)


def _foreign_rows(nf, n, p):
    """The rows of x_t that hold the intercept and the lags of the nf foreign variables."""
    return np.concatenate([[0], (np.arange(1, nf + 1)[:, None] + n * np.arange(p)).ravel(order='F')])


def _soe_prior(p, n, lev, c1, c3, s2):
    """The prior variances VA and means B0 of the coefficients on x_t: a mean of one on the own
    first lag of the variables lev, zero elsewhere."""
    VA = np.concatenate([[c3], np.kron(1 / np.arange(1, p + 1)**2, c1 / s2)])
    B0 = np.zeros((1 + n * p, n))
    B0[1 + lev, lev] = 1
    return VA, B0


def _soe_lml(Y, Z, nf, lev, c1, c3, s2):
    """The log marginal likelihood of the VAR with block exogeneity: the sum over the two
    blocks."""
    n = Y.shape[1]
    p = (Z.shape[1] - 1) // n
    nd = n - nf
    iff = _foreign_rows(nf, n, p)
    VA, B0 = _soe_prior(p, n, lev, c1, c3, s2)
    return (ncp(Y[:, :nf], Z[:, iff], VA[iff], nf + 2, np.diag(s2[:nf]),
                B0[np.ix_(iff, np.arange(nf))])[0]
            + ncp(Y[:, nf:], np.hstack([Z, Y[:, :nf]]), np.concatenate([VA, 1 / s2[:nf]]), n + 2,
                  np.diag(s2[nf:]), np.vstack([B0[:, nf:], np.zeros((nf, nd))]))[0])
