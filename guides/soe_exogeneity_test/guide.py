"""guide - the code of guides/soe_exogeneity_test/README.md: the log Bayes factor for block
exogeneity in the VAR of guides/soe_var, in closed form. Section 3 is the code to adapt.
"""

import os

# one BLAS thread, set before NumPy loads (see Performance in the README of the repository)
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

import bvar_toolkit as bvt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
names = ['AU GDP growth', 'AU CPI inflation', 'AU interest rate', 'AUD depreciation']


def log_bf(Yfull, p, nus, lev, c3, f):
    """the log Bayes factor for block exogeneity, one for each entry of f, from a sample whose
    first max(p, 4) rows are the presample: the log marginal likelihood of the US block without
    the Australian lags, minus that with them when f multiplies their prior variances; c1
    maximizes the marginal likelihood of the VAR with block exogeneity"""
    q0 = max(p, 4)
    res = bvt.models.var_soe(Yfull[:q0], Yfull[q0:], p, nus, lev=lev, c3=c3, nsim=0)
    Ys, Zs = bvt.util.build_lags(Yfull[q0 - p:], p)
    n = Ys.shape[1]
    k = Zs.shape[1]
    us = np.arange(nus)
    VA, B0 = res.VA, res.B0
    nu0 = nus + 2
    S0 = np.diag(res.s2[us])
    ius = np.concatenate([[0], (1 + us[:, None] + n * np.arange(p)).ravel(order='F')])
    iau = np.setdiff1d(np.arange(1, k), ius)
    lml_r = bvt.ml.ncp(Ys[:, us], Zs[:, ius], VA[ius], nu0, S0, B0[np.ix_(ius, us)])[0]
    lbf = np.zeros(len(f))
    for j in range(len(f)):
        VAu = VA.copy()
        VAu[iau] = f[j] * VA[iau]
        lbf[j] = lml_r - bvt.ml.ncp(Ys[:, us], Zs, VAu, nu0, S0, B0[:, us])[0]
    return lbf


def llike(Y, X, B, Sig):
    """the log likelihood of the multivariate regression Y = X B + E with rows of E ~ N(0, Sig)"""
    T, m = Y.shape
    C = np.linalg.cholesky(Sig)
    E = np.linalg.solve(C, (Y - X @ B).T)
    return -T * m / 2 * np.log(2 * np.pi) - T * np.sum(np.log(np.diag(C))) - .5 * np.sum(E**2)


def m2s(x):
    """a vector as '[a b c]', each entry in its shortest form"""
    return '[' + ' '.join(f'{v:g}' for v in np.ravel(x)) + ']'


# ---- 1. the true model of guides/soe_var: the VAR with block exogeneity fitted to the data ----
D = pd.read_csv(os.path.join(os.path.dirname(HERE), 'data', 'soe_Q.csv'),
                float_precision='round_trip')
data = D.iloc[:, 1:9].to_numpy()          # 1984Q1-2019Q4: the US block, then Australia
nus, nau = 4, 4
n = nus + nau
us = np.arange(nus)
au = np.arange(nus, n)
lev = [2, 3, 6]                           # the variables in levels: the two rates and the premium
c3 = 10**2                                # the intercepts
p = 3                                     # the lag length of guides/soe_var
Y, Z = bvt.util.build_lags(data, p)       # x_t = (1, y_{t-1}', ..., y_{t-p}')'
T, k = Z.shape
# the intercept and the US lags in x_t
ius = np.concatenate([[0], (1 + us[:, None] + n * np.arange(p)).ravel(order='F')])
iau = np.setdiff1d(np.arange(1, k), ius)  # the Australian lags in x_t
Xus = Z[:, ius]
Xau = np.hstack([Z, Y[:, us]])
Bus = np.linalg.lstsq(Xus, Y[:, us], rcond=None)[0]   # least squares, block by block
Bau = np.linalg.lstsq(Xau, Y[:, au], rcond=None)[0]
Uus = Y[:, us] - Xus @ Bus
Sus = Uus.T @ Uus / (T - Xus.shape[1])
Uau = Y[:, au] - Xau @ Bau
Om = Uau.T @ Uau / (T - Xau.shape[1])
Atrue, Sigtrue = bvt.util.soe_reduced_form(Bus, Bau, Sus, Om)

# ---- 2. the sample of guides/soe_var ----
q0 = max(p, 4)                            # presample quarters: p lags, four for the AR(4) fits
rng = np.random.default_rng(1)
Yfull = bvt.util.simulate_var(Atrue, Sigtrue, T + q0, rng=rng)[0]   # presample, then y_1, ..., y_T
Ys, Zs = bvt.util.build_lags(Yfull[q0 - p:], p)   # y_1, ..., y_T and their regressors

# ---- 3. the two marginal likelihoods of the US block: the code to adapt ----
res = bvt.models.var_soe(Yfull[:q0], Ys, p, nus, lev=lev, c3=c3, nsim=0)
c1 = res.c1                               # the shrinkage of guides/soe_var
s2 = res.s2                               # AR(4) variances of the sample
VA, B0 = res.VA, res.B0                   # the prior variances and means on x_t
nu0 = nus + 2
S0 = np.diag(s2[us])                      # Sig_us ~ IW(nu0, S0) in both models
lml_r = bvt.ml.ncp(Ys[:, us], Zs[:, ius], VA[ius], nu0, S0,
                   B0[np.ix_(ius, us)])[0]                       # block exogeneity
lml_u = bvt.ml.ncp(Ys[:, us], Zs, VA, nu0, S0, B0[:, us])[0]    # with the Australian lags
lbf = lml_r - lml_u                       # the log Bayes factor for block exogeneity
assert abs(lbf - log_bf(Yfull, p, nus, lev, c3, [1])[0]) < 1e-10

# ---- 4. the prior variances of the Australian lags ----
fs = 10.0**np.arange(-2, 4)               # multiples of the Australian lags' prior variances
lbf_f = log_bf(Yfull, p, nus, lev, c3, fs)            # the sample
lbf_data_f = log_bf(data, p, nus, lev, c3, fs)        # the data
lbf_data = lbf_data_f[fs == 1][0]

# ---- 5. one Australian variable at a time: the adaptation ----
lbf_j = np.zeros(nau)
for j in range(nau):
    keep = np.setdiff1d(np.arange(k), 1 + au[j] + n * np.arange(p))   # x_t without variable j
    lbf_j[j] = bvt.ml.ncp(Ys[:, us], Zs[:, keep], VA[keep], nu0, S0,
                          B0[np.ix_(keep, us)])[0] - lml_u

# ---- the results ----
print(f'\nthe sample: {T} quarters; each US equation has {ius.size} coefficients, {k} with the '
      f'Australian lags; c1 = {c1:.3f}')
print(f'log marginal likelihood of the US block: {lml_r:.2f} with block exogeneity, '
      f'{lml_u:.2f} without')
print(f'log Bayes factor for block exogeneity {lbf:.2f}; posterior probability '
      f'1 - {1 / (1 + np.exp(lbf)):.1e}')
print(f'on the data: log Bayes factor {lbf_data:.2f}')
print(f'\nmultiples of the prior variances of the Australian lags: {m2s(fs)}')
print(f'  log Bayes factor, the sample: {m2s(np.round(lbf_f, 2))}')
print(f'  log Bayes factor, the data:   {m2s(np.round(lbf_data_f, 2))}')
print(f'  rise per tenfold increase, the sample: {m2s(np.round(np.diff(lbf_f), 2))}')
print(f'  rise per tenfold increase, the data:   {m2s(np.round(np.diff(lbf_data_f), 2))}')
print(f'  its limit, half of the {nus * iau.size} coefficients times log(10): '
      f'{nus * iau.size / 2 * np.log(10):.2f}')
print('\none Australian variable at a time, log Bayes factor for excluding its lags:')
for j in range(nau):
    print(f'  {names[j]:<17s} {lbf_j[j]:6.2f}')

# ---- the checks ----
# Bayes' theorem at the true values:
# log p(Y) = log p(Y | B, Sig) + log p(B, Sig) - log p(B, Sig | Y)
_, Bh_r, K_r, Sh_r = bvt.ml.ncp(Ys[:, us], Zs[:, ius], VA[ius], nu0, S0, B0[np.ix_(ius, us)])
_, Bh_u, K_u, Sh_u = bvt.ml.ncp(Ys[:, us], Zs, VA, nu0, S0, B0[:, us])
B_r = Atrue[np.ix_(ius, us)]
B_u = Atrue[:, us]
Sig0 = Sigtrue[np.ix_(us, us)]
id_r = (llike(Ys[:, us], Zs[:, ius], B_r, Sig0)
        + bvt.ml.lniwpdf(B_r, Sig0, B0[np.ix_(ius, us)], sp.diags_array(1 / VA[ius]), nu0, S0)
        - bvt.ml.lniwpdf(B_r, Sig0, Bh_r, K_r, nu0 + T, Sh_r))
id_u = (llike(Ys[:, us], Zs, B_u, Sig0)
        + bvt.ml.lniwpdf(B_u, Sig0, B0[:, us], sp.diags_array(1 / VA), nu0, S0)
        - bvt.ml.lniwpdf(B_u, Sig0, Bh_u, K_u, nu0 + T, Sh_u))
print(f"\nBayes' theorem at the true values against the closed form: gaps {id_r - lml_r:.1e} "
      f'and {id_u - lml_u:.1e}')
# the unrestricted VAR of guides/soe_var, under one natural conjugate prior for the
# eight equations with Sig ~ IW(n + 2, diag(s2)): the posterior of its US equations has the
# mean and the scale matrix of the US block with the Australian lags
_, Bh_var, _, Sh_var = bvt.ml.ncp(Ys, Zs, VA, n + 2, np.diag(s2), B0)
gap_var = [np.max(np.abs(Bh_var[:, us] - Bh_u)), np.max(np.abs(Sh_var[np.ix_(us, us)] - Sh_u))]
print(f'the unrestricted VAR of guides/soe_var, US equations: posterior mean gap '
      f'{gap_var[0]:.1e}, scale matrix gap {gap_var[1]:.1e}')
assert np.max(np.abs([id_r - lml_r, id_u - lml_u, *gap_var])) < 1e-8, \
    'the closed form disagrees with the identities of the marginal likelihood'
