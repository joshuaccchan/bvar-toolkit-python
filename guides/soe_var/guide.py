"""guide - the code of guides/soe_var/README.md: a VAR for a small open economy, Australia with a
US block, in which the Australian variables do not enter the US equations, estimated block by
block. Sections 1 and 3 are the code to adapt. Saves fig_us_coef.png next to this file.
"""

import os

# one BLAS thread, set before NumPy loads (see Performance in the README of the repository)
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.linalg import block_diag, solve_triangular  # noqa: E402

import bvar_toolkit as bvt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(1)
stream = bvt.Stream(rng)                  # the draws of rng, under MATLAB's names
names = ['US GDP growth', 'US CPI inflation', 'federal funds rate', 'excess bond premium',
         'AU GDP growth', 'AU CPI inflation', 'AU interest rate', 'AUD depreciation']


def lniw(Sig, nu, S):
    """the log density of the inverse-Wishart distribution IW(nu, S) at Sig"""
    m = Sig.shape[0]
    return (nu / 2 * bvt.util.ldet(S) - nu * m / 2 * np.log(2) - bvt.util.mgammaln(m, nu / 2)
            - (nu + m + 1) / 2 * bvt.util.ldet(Sig) - .5 * np.trace(np.linalg.solve(Sig, S)))


def restricted_gls(Y, Z, ius, nus, Sig):
    """generalized least squares on the stacked equations of the reduced-form VAR with zeros on
    the Australian lags of the US equations, given the error covariance matrix Sig"""
    T, n = Y.shape
    k = Z.shape[1]
    X = block_diag(np.kron(np.eye(nus), Z[:, ius]), np.kron(np.eye(n - nus), Z))
    W = np.kron(np.linalg.inv(Sig), np.eye(T))
    b = np.linalg.solve(X.T @ W @ X, X.T @ W @ Y.ravel(order='F'))
    A = np.zeros((k, n))
    m = ius.size * nus
    A[np.ix_(ius, np.arange(nus))] = b[:m].reshape(ius.size, nus, order='F')
    A[:, nus:] = b[m:].reshape(k, n - nus, order='F')
    return A


def mat(x, d):
    """a vector rounded to d decimals, as '[a b c]'"""
    return '[' + ' '.join(f'{v:.{d}f}' for v in np.ravel(x)) + ']'


# ---- 1. the VAR with block exogeneity fitted to the data: the code to adapt ----
D = pd.read_csv(os.path.join(os.path.dirname(HERE), 'data', 'soe_Q.csv'),
                float_precision='round_trip')
data = D.iloc[:, 1:9].to_numpy()          # 1984Q1-2019Q4: the US block, then Australia
nus, nau = 4, 4
n = nus + nau
us, au = np.arange(nus), np.arange(nus, n)
lev = [2, 3, 6]                           # the variables in levels: the two rates and the premium
c3 = 10**2                                # the prior variance of the intercepts
pmax = 6
lml = np.zeros(pmax)
c1q = np.zeros(pmax)
for q in range(1, pmax + 1):              # the lag length and the shrinkage, on the same quarters
    rq = bvt.models.var_soe(data[:pmax], data[pmax:], q, nus, lev=lev, c3=c3, nsim=0)
    c1q[q - 1], lml[q - 1] = rq.c1, rq.lml   # the chosen c1 and its log marginal likelihood
p = int(np.argmax(lml)) + 1
Y, Z = bvt.util.build_lags(data, p)       # x_t = (1, y_{t-1}', ..., y_{t-p}')'
T, k = Z.shape
# the intercept and the US lags in x_t
ius = np.concatenate([[0], (np.arange(1, nus + 1)[:, None] + n * np.arange(p)).ravel(order='F')])
Xus = Z[:, ius]                           # the US block: its own lags
Xau = np.hstack([Z, Y[:, us]])            # Australia: all lags and the current US variables
Bus = np.linalg.lstsq(Xus, Y[:, us], rcond=None)[0]   # least squares, block by block
Bau = np.linalg.lstsq(Xau, Y[:, au], rcond=None)[0]
Uus = Y[:, us] - Xus @ Bus
Sus = Uus.T @ Uus / (T - Xus.shape[1])
Uau = Y[:, au] - Xau @ Bau
Om = Uau.T @ Uau / (T - Xau.shape[1])
Atrue, Sigtrue = bvt.util.soe_reduced_form(Bus, Bau, Sus, Om)   # the reduced form

# ---- 2. a sample from the true model ----
F = np.vstack([Atrue[1:].T, np.hstack([np.eye(n * (p - 1)), np.zeros((n * (p - 1), n))])])
rho = np.max(np.abs(np.linalg.eigvals(F)))   # the largest modulus of the companion matrix
q0 = max(p, 4)                            # presample quarters: p lags, four for the AR(4) fits
Yfull = bvt.util.simulate_var(Atrue, Sigtrue, T + q0, rng=stream)[0]  # presample, y_1, ..., y_T
Ys, Zs = bvt.util.build_lags(Yfull[q0 - p:], p)   # y_1, ..., y_T and their regressors

# ---- 3. the posterior of each block: the code to adapt ----
res = bvt.models.var_soe(Yfull[:q0], Ys, p, nus, lev=lev, c3=c3, nsim=0)
c1 = res.c1                               # the shrinkage chosen by the marginal likelihood
s2 = res.s2                               # AR(4) variances of the sample
VA, B0 = res.VA, res.B0                   # the prior variances and means on x_t
VAus, B0us = VA[ius], B0[np.ix_(ius, us)]   # the US block
VAau = np.concatenate([VA, 1 / s2[us]])   # Australia: the current US variables, not shrunk
B0au = np.vstack([B0[:, au], np.zeros((nus, nau))])
nu0us, S0us = nus + 2, np.diag(s2[us])    # Sig_us ~ IW(nu0us, S0us)
nu0au, S0au = n + 2, np.diag(s2[au])      # Omega ~ IW(nu0au, S0au)
_, Bhat_us, K_us, Shat_us = bvt.ml.ncp(Ys[:, us], Zs[:, ius], VAus, nu0us, S0us, B0us)
_, Bhat_au, K_au, Shat_au = bvt.ml.ncp(Ys[:, au], np.hstack([Zs, Ys[:, us]]), VAau, nu0au, S0au,
                                       B0au)
R = 10000                                 # independent draws, block by block
Bus_d, Sus_d = np.zeros((ius.size, nus, R)), np.zeros((nus, nus, R))
Bau_d, Om_d = np.zeros((k + nus, nau, R)), np.zeros((nau, nau, R))
A_d = np.zeros((k, n, R))
Cus, Cau = np.linalg.cholesky(K_us), np.linalg.cholesky(K_au)
st = rng.bit_generator.state              # the state of the generator before the draws
for r in range(R):
    Sus_d[:, :, r] = stream.iwishrnd(Shat_us, nu0us + T)   # the US block
    Bus_d[:, :, r] = Bhat_us + solve_triangular(Cus, stream.randn(ius.size, nus), lower=True,
                                                trans='T') @ np.linalg.cholesky(Sus_d[:, :, r]).T
    Om_d[:, :, r] = stream.iwishrnd(Shat_au, nu0au + T)   # Australia, independent of the US block
    Bau_d[:, :, r] = Bhat_au + solve_triangular(Cau, stream.randn(k + nus, nau), lower=True,
                                                trans='T') @ np.linalg.cholesky(Om_d[:, :, r]).T
    A_d[:, :, r] = bvt.util.soe_reduced_form(Bus_d[:, :, r], Bau_d[:, :, r], Sus_d[:, :, r],
                                             Om_d[:, :, r])[0]

# the unrestricted VAR, under the natural conjugate prior with the same VA and B0
nu0un = n + 2
_, Bhat_un, K_un, Shat_un = bvt.ml.ncp(Ys, Zs, VA, nu0un, np.diag(s2), B0)
Cun = np.linalg.cholesky(K_un)
Bun_d = np.zeros((k, n, R))
for r in range(R):
    z = stream.randn(k, n)
    Bun_d[:, :, r] = Bhat_un + solve_triangular(Cun, z, lower=True, trans='T') \
        @ np.linalg.cholesky(stream.iwishrnd(Shat_un, nu0un + T)).T

# ---- the results ----
print(f'\nthe data: {data.shape[0]} quarters; log marginal likelihood by lag length, 1 to {pmax}, '
      f'on the last {data.shape[0] - pmax}:')
print(f'  {mat(lml, 2)}')
print(f'  with c1 = {mat(c1q, 3)}')
print(f'the chosen lag length {p}, {lml[p - 1] - lml[p - 2]:.2f} above {p - 1} lags and '
      f'{lml[p - 1] - lml[p]:.2f} above {p + 1}; {T} quarters after the first {p}')
print(f'{ius.size} coefficients in each US equation, {k + nus} in each Australian one')
print(f'the true model: largest modulus of the companion matrix {rho:.3f}')
print(f'  own first lags of the variables in levels: {mat(Atrue[1 + np.array(lev), lev], 2)}')
print(f'true error sd: {mat(np.sqrt(np.diag(Sigtrue)), 2)}')
print('current US coefficients in the Australian equations (rows AU GDP, CPI, rate, AUD):')
print(np.array2string(np.round(Bau[-nus:].T, 2), precision=2, floatmode='fixed'))
r04 = bvt.models.var_soe(Yfull[:q0], Ys, p, nus, lev=lev, c3=c3, c1=.04, nsim=0)
print(f'the sample: c1 = {c1:.3f} by the marginal likelihood, {res.lml - r04.lml:.2f} log points '
      'above c1 = 0.04')

iaulag = np.setdiff1d(np.arange(1, k), ius)    # the Australian lags in x_t
cun = Bun_d[iaulag][:, us]                     # their coefficients in the US equations
mun = cun.mean(axis=2)
qun = np.quantile(cun, [.05, .95], axis=2, method='hazen')   # 'hazen' is MATLAB's quantile
nout = int(np.sum((qun[0] > 0) | (qun[1] < 0)))
print(f'\nthe US equations of the unrestricted VAR: {mun.size} coefficients on Australian lags')
print(f'  posterior means from {mun.min():.2f} to {mun.max():.2f}; {nout} of the 90% intervals '
      'exclude 0')
# the mean absolute error of the posterior means over the coefficients of the US equations that
# both VARs estimate: the intercepts and the coefficients on the US lags
atrue_us = Atrue[np.ix_(ius, us)]


def mae(B):
    return np.mean(np.abs(B - atrue_us))


Ahat, Ahat_un = A_d.mean(axis=2), Bun_d.mean(axis=2)
print(f'US equations, mean absolute error of the posterior means over the {ius.size * nus} '
      f'coefficients of both VARs: restricted {mae(Ahat[np.ix_(ius, us)]):.3f}, unrestricted '
      f'{mae(Ahat_un[np.ix_(ius, us)]):.3f}')
# the shortcut that Zha (1999, pp. 298-299) calls incorrect: unrestricted draws with the
# Australian lags of the US equations set to zero, the other coefficients left as they are
gap = (Ahat_un[np.ix_(ius, us)] - Ahat[np.ix_(ius, us)]) / A_d[np.ix_(ius, us)].std(axis=2, ddof=1)
print(f'US equations, the other coefficients: zeroed unrestricted against restricted, largest gap '
      f'{np.max(np.abs(gap)):.2f} posterior sd')

# ---- the checks ----
# least squares by block against the first-order conditions of maximum likelihood of the
# restricted VAR, whose covariance matrices divide by T: GLS on the stacked equations at the
# covariance matrix of the block fit returns the coefficients of the block fit, and those
# coefficients return its covariance matrix
Ablock, Sblock = bvt.util.soe_reduced_form(Bus, Bau, Uus.T @ Uus / T, Uau.T @ Uau / T)
Agls = restricted_gls(Y, Z, ius, nus, Sblock)
Ugls = Y - Z @ Agls
gls_cov = np.max(np.abs(Sblock - Ugls.T @ Ugls / T))
print(f'\nleast squares by block against maximum likelihood: GLS coefficients '
      f'{np.max(np.abs(Ablock - Agls)):.1e}, covariance {gls_cov:.1e}')


# the draws against the posterior moments: E(B) = Bhat, E(Sig) = Shat/(nu0 + T - m - 1)
def gm(Bd, Bh):
    return np.max(np.abs(Bd.mean(axis=2) - Bh) / Bd.std(axis=2, ddof=1))


def gs(Sd, Sh, nu, m):
    return np.max(np.abs(Sd.mean(axis=2) - Sh / (nu - m - 1))) / np.max(np.abs(Sh / (nu - m - 1)))


print(f'draws against the posterior: means {gm(Bus_d, Bhat_us):.3f} and {gm(Bau_d, Bhat_au):.3f} '
      f'posterior sd; covariances {gs(Sus_d, Shat_us, nu0us + T, nus):.1e} and '
      f'{gs(Om_d, Shat_au, nu0au + T, nau):.1e} relative')
# bvt.models.var_soe takes the same draws in one call, from the same state of the generator
rng.bit_generator.state = st
rd = bvt.models.var_soe(Yfull[:q0], Ys, p, nus, lev=lev, c3=c3, nsim=R, rng=stream)
gap_core = np.max(np.abs(rd.A - A_d.reshape(k * n, R, order='F').T))
print(f'bvt.models.var_soe against these draws: largest gap {gap_core:.1e}')
assert gap_core == 0, 'bvt.models.var_soe takes other draws'
# the prior of the error covariance matrix: with Sig_us ~ IW(nus + 2, S0us), Omega ~ IW(n + 2,
# S0au) and the current US coefficients G0' | Omega ~ N(0, Omega kron diag(1/s2[us])), the
# matrix Sig of the reduced form is IW(n + 2, diag(s2)). The two log densities agree at the true
# values, with the Jacobian |Sig_us|^nau of the map from (Sig_us, G0, Omega) to Sig
lp_blocks = lniw(Sus, nu0us, S0us) + bvt.ml.lniwpdf(Bau[k:], Om, np.zeros((nus, nau)),
                                                    np.diag(s2[us]), nu0au, S0au)
lp_full = lniw(Sigtrue, n + 2, np.diag(s2)) + nau * bvt.util.ldet(Sus)
print(f'the prior of Sig from the two blocks against IW(n + 2, diag(s2)): gap '
      f'{lp_blocks - lp_full:.1e}')

# ---- the figure: coefficients of the US equations on the Australian lags, unrestricted VAR ----
fig, ax = plt.subplots(figsize=(7.1, 3.1))
m = mun.ravel(order='F')                  # the twelve coefficients of each US equation in turn
lo, hi = qun[0].ravel(order='F'), qun[1].ravel(order='F')
x = np.arange(1, m.size + 1)
ax.axhline(0, color='k', lw=.5)
h1 = ax.vlines(x, lo, hi, color=(.6, .6, .6), lw=1.5)
h2, = ax.plot(x, m, 'ko', ms=4)
nlag = nau * p
for j in range(1, nus):
    ax.axvline(j * nlag + .5, color=(.5, .5, .5), ls=':', lw=.8)
ax.set_xlim(0, m.size + 1)
ax.spines[['top', 'right']].set_visible(False)
ax.set_xticks((nlag + 1) / 2 + np.arange(nus) * nlag, [names[i] for i in us], fontsize=8)
ax.tick_params(axis='x', length=0)
ax.tick_params(axis='y', labelsize=8)
ax.set_ylabel('coefficient', fontsize=9)
fig.legend([h2, h1], ['posterior mean', '90% credible interval'], loc='lower center', ncols=2,
           frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .08, 1, 1))
fig.savefig(os.path.join(HERE, 'fig_us_coef.png'), dpi=150)
plt.close(fig)
