"""guide - the code of guides/soe_conditional_forecast/README.md: forecasts of the Australian
variables in the VAR of guides/soe_var, conditional on a path for the US variables. Section 4
and the function cond_forecast above it are the code to adapt. Saves fig_scenario.png next to
this file.
"""

import os

# one BLAS thread, set before NumPy loads (see Performance in the README of the repository)
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import bvar_toolkit as bvt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
names = ['US GDP', 'US CPI', 'federal funds rate', 'excess bond premium',
         'AU GDP', 'AU CPI', 'AU interest rate', 'Australian dollar']


def cond_forecast(A, Sig, ylag, yf, us, au):
    """the mean m and standard deviation sd of the variables au, 1 to H quarters ahead, given the
    path yf (H x len(us)) of the variables us, in a reduced-form VAR with block exogeneity: A is
    k x n with the intercept first, Sig is n x n and ylag is n x p, the most recent column first.
    The errors of au are G0 times those of us plus a remainder with covariance Om, so given the
    path the forecast of au is the regression of the Australian block run forward."""
    n, p = ylag.shape
    H = yf.shape[0]
    nd = len(au)
    # the projection of the Australian errors on the US errors
    G0 = np.linalg.solve(Sig[np.ix_(us, us)], Sig[np.ix_(us, au)]).T
    Om = Sig[np.ix_(au, au)] - G0 @ Sig[np.ix_(us, au)]   # the covariance of the remainder
    Phi = A[1:].reshape(p, n, n).transpose(0, 2, 1)      # Phi[l]: the coefficients on lag l+1
    m = np.zeros((nd, H))
    sd = np.zeros((nd, H))
    Psi = np.zeros((H, nd, nd))
    Psi[0] = np.eye(nd)
    yl = ylag.copy()
    V = np.zeros((nd, nd))
    for h in range(H):
        yh = A[0].copy()
        for lag in range(p):
            yh = yh + Phi[lag] @ yl[:, lag]              # the forecast one quarter ahead
        y = yh.copy()
        y[us] = yf[h]                                    # the US values on the path
        y[au] = yh[au] + G0 @ (y[us] - yh[us])           # the Australian mean given them
        yl = np.column_stack([y, yl[:, :p - 1]])
        for lag in range(1, min(h, p) + 1):
            Psi[h] = Psi[h] + Phi[lag - 1][np.ix_(au, au)] @ Psi[h - lag]
        V = V + Psi[h] @ Om @ Psi[h].T
        m[:, h] = y[au]
        sd[:, h] = np.sqrt(np.diag(V))
    return m, sd


def joint_conditional(A, Sig, ylag, yf, us, au):
    """the same moments from the joint Gaussian forecast of all n variables over H quarters, by
    the formulas of the conditional normal distribution: the check of cond_forecast"""
    n, p = ylag.shape
    H = yf.shape[0]
    Phi = A[1:].reshape(p, n, n).transpose(0, 2, 1)
    mu = np.zeros((n, H))
    yl = ylag.copy()
    for h in range(H):
        yh = A[0].copy()
        for lag in range(p):
            yh = yh + Phi[lag] @ yl[:, lag]
        mu[:, h] = yh
        yl = np.column_stack([yh, yl[:, :p - 1]])
    Psi = np.zeros((H, n, n))                            # the moving-average coefficients
    Psi[0] = np.eye(n)
    for h in range(1, H):
        for lag in range(1, min(h, p) + 1):
            Psi[h] = Psi[h] + Phi[lag - 1] @ Psi[h - lag]
    M = np.zeros((n * H, n * H))
    for h in range(H):
        for g in range(h + 1):
            M[h * n:(h + 1) * n, g * n:(g + 1) * n] = Psi[h - g]
    C = M @ np.kron(np.eye(H), Sig) @ M.T                # the covariance of the stacked forecast
    iu = (np.asarray(us)[:, None] + n * np.arange(H)).ravel(order='F')
    ia = (np.asarray(au)[:, None] + n * np.arange(H)).ravel(order='F')
    x = yf.ravel() - mu.ravel(order='F')[iu]
    mj = mu.ravel(order='F')[ia] + C[np.ix_(ia, iu)] @ np.linalg.solve(C[np.ix_(iu, iu)], x)
    Cj = C[np.ix_(ia, ia)] - C[np.ix_(ia, iu)] @ np.linalg.solve(C[np.ix_(iu, iu)],
                                                                 C[np.ix_(iu, ia)])
    m = mj.reshape(len(au), H, order='F')
    sd = np.sqrt(np.diag(Cj)).reshape(len(au), H, order='F')
    return m, sd


def level(x, ig):
    """the responses of the rows ig, which are 400 times log differences, as responses of the
    level in log points times 100; x may have pages, one per draw"""
    x = x.copy()
    x[ig] = np.cumsum(x[ig], axis=1) / 4
    return x


def r2(x):
    """a vector rounded to two decimals, as '[a b c]'"""
    return '[' + ' '.join(f'{v:g}' for v in np.round(np.ravel(x), 2)) + ']'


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
ius = np.concatenate([[0], (np.arange(1, nus + 1)[:, None] + n * np.arange(p)).ravel(order='F')])
Xus = Z[:, ius]
Xau = np.hstack([Z, Y[:, us]])
Bus = np.linalg.lstsq(Xus, Y[:, us], rcond=None)[0]      # least squares, block by block
Bau = np.linalg.lstsq(Xau, Y[:, au], rcond=None)[0]
Uus = Y[:, us] - Xus @ Bus
Sus = Uus.T @ Uus / (T - Xus.shape[1])
Uau = Y[:, au] - Xau @ Bau
Om = Uau.T @ Uau / (T - Xau.shape[1])
Atrue, Sigtrue = bvt.util.soe_reduced_form(Bus, Bau, Sus, Om)

# ---- 2. the sample of guides/soe_var ----
rng = np.random.default_rng(1)
q0 = max(p, 4)                            # presample quarters: p lags, four for the AR(4) fits
Yfull = bvt.util.simulate_var(Atrue, Sigtrue, T + q0, rng=rng)[0]   # the presample, then y_1, ...

# ---- 3. draws from the posterior of the two blocks, as in guides/soe_var ----
R = 10000
res = bvt.models.var_soe(Yfull[:q0], Yfull[q0:], p, nus, lev=lev, c3=c3, nsim=R, rng=rng)

# ---- 4. the forecasts given a US path: the code to adapt ----
H = 8                                     # quarters ahead
ig = [0, 1, 3]                            # the Australian variables in growth rates
ylag = Yfull[::-1][:p].T                  # the last p quarters, the most recent first
mu_u, sd_u = bvt.forecast.predictive(res.A, res.Sig, ylag, H)   # unconditional, R x n x H
yf_base = mu_u[:, us, :].mean(axis=0).T   # the baseline US path: the mean forecast, H x nus
yf_scen = yf_base.copy()
yf_scen[:4, 3] += 1                       # the scenario: the premium one point higher for a year
m_base = np.zeros((nau, H, R))
s_base = np.zeros((nau, H, R))
m_scen = np.zeros((nau, H, R))
for r in range(R):
    A = res.A[r].reshape(k, n, order='F')                # draw r
    Sig = res.Sig[r]
    m_base[:, :, r], s_base[:, :, r] = cond_forecast(A, Sig, ylag, yf_base, us, au)
    m_scen[:, :, r] = cond_forecast(A, Sig, ylag, yf_scen, us, au)[0]
eff = level(m_scen - m_base, ig)          # the effect of the scenario, levels for growth rates
# the median and the 90 percent credible band; 'hazen' is the definition of MATLAB's quantile
qeff = np.quantile(eff, [.05, .5, .95], axis=2, method='hazen')     # 3 x nau x H
eff_true = level(cond_forecast(Atrue, Sigtrue, ylag, yf_scen, us, au)[0]
                 - cond_forecast(Atrue, Sigtrue, ylag, yf_base, us, au)[0], ig)
# the 90 percent predictive bands of the Australian variables, without and with the US path
wid = np.zeros((nau, H, 2))
for i in range(nau):
    for h in range(H):
        wid[i, h, 0] = np.diff(bvt.forecast.mixquantile(mu_u[:, au[i], h], sd_u[:, au[i], h],
                                                        [.05, .95]))[0]
        wid[i, h, 1] = np.diff(bvt.forecast.mixquantile(m_base[i, h], s_base[i, h],
                                                        [.05, .95]))[0]

# ---- 5. the premium of 2008 and 2009: the adaptation ----
yf_gfc = yf_base.copy()
yf_gfc[:, 3] = data[96:104, 3]            # the premium in 2008Q1-2009Q4
m_gfc = np.zeros((nau, H, R))
for r in range(R):
    A = res.A[r].reshape(k, n, order='F')
    Sig = res.Sig[r]
    m_gfc[:, :, r] = cond_forecast(A, Sig, ylag, yf_gfc, us, au)[0]
q_gfc = np.quantile(level(m_gfc - m_base, ig), [.05, .5, .95], axis=2, method='hazen')
gfc_true = level(cond_forecast(Atrue, Sigtrue, ylag, yf_gfc, us, au)[0]
                 - cond_forecast(Atrue, Sigtrue, ylag, yf_base, us, au)[0], ig)

# ---- the results ----
print(f'\nthe sample: c1 = {res.c1:.3f}; the scenario raises the premium by one point in quarters '
      f'1 to 4 and keeps the other US variables at their baseline')
print(f'the baseline premium path: {r2(yf_base[:, 3])}')
print('effect of the scenario after 1, 4 and 8 quarters: true | posterior median (90% '
      'credible band); GDP, CPI and the dollar in log points')
for i in range(nau):
    print(f'  {names[au[i]]:<20s}' + ''.join(
        f' {eff_true[i, h - 1]:6.2f} | {qeff[1, i, h - 1]:6.2f} ({qeff[0, i, h - 1]:6.2f}, '
        f'{qeff[2, i, h - 1]:6.2f})' for h in [1, 4, 8]))
hpk = np.argmax(np.abs(eff_true), axis=1)
for i in range(nau):
    print(f'  {names[au[i]]:<20s} largest true effect {eff_true[i, hpk[i]]:.2f} after '
          f'{hpk[i] + 1} quarters')
print(f'a true depreciation of {eff_true[3, 3]:.2f} log points after 4 quarters: the Australian '
      f'dollar buys {100 * (1 - np.exp(-eff_true[3, 3] / 100)):.2f} percent fewer US dollars')
out = (eff_true < qeff[0]) | (eff_true > qeff[2])   # true effects outside the band
print(f'horizons, of {H}, at which the band misses the true effect, by variable: '
      f'{out.sum(axis=1).tolist()}')
for i in np.flatnonzero(out.any(axis=1)):
    print(f'  {names[au[i]]:<20s} after {(np.flatnonzero(out[i]) + 1).tolist()} quarters')
print('\nwidth of the 90% predictive band, as the variables enter the VAR, after 1, 4 and '
      '8 quarters: without | with the US path (percent narrower)')
for i in range(nau):
    print(f'  {names[au[i]]:<20s}' + ''.join(
        f' {wid[i, h - 1, 0]:6.2f} | {wid[i, h - 1, 1]:6.2f} '
        f'({100 * (1 - wid[i, h - 1, 1] / wid[i, h - 1, 0]):4.1f})' for h in [1, 4, 8]))
print(f'\nthe premium of 2008Q1-2009Q4: {r2(yf_gfc[:, 3])}')
print('its effect after 4 and 8 quarters: true | posterior median (90% credible band)')
for i in range(nau):
    print(f'  {names[au[i]]:<20s}' + ''.join(
        f' {gfc_true[i, h - 1]:6.2f} | {q_gfc[1, i, h - 1]:6.2f} ({q_gfc[0, i, h - 1]:6.2f}, '
        f'{q_gfc[2, i, h - 1]:6.2f})' for h in [4, 8]))
out_gfc = (gfc_true < q_gfc[0]) | (gfc_true > q_gfc[2])
print(f'horizons, of {H}, at which the band misses the true effect, by variable: '
      f'{out_gfc.sum(axis=1).tolist()}')
for i in np.flatnonzero(out_gfc.any(axis=1)):
    print(f'  {names[au[i]]:<20s} after {(np.flatnonzero(out_gfc[i]) + 1).tolist()} quarters')

# ---- the checks ----
# the conditional distribution of the joint forecast of the VAR, from its stacked mean and
# covariance over the H quarters, for the true model and the first five draws
gap_joint = 0.0
for r in range(-1, 5):
    if r < 0:
        A, Sig = Atrue, Sigtrue
    else:
        A, Sig = res.A[r].reshape(k, n, order='F'), res.Sig[r]
    mc, sc = cond_forecast(A, Sig, ylag, yf_scen, us, au)
    mj, sj = joint_conditional(A, Sig, ylag, yf_scen, us, au)
    gap_joint = max(gap_joint, np.max(np.abs(mc - mj)), np.max(np.abs(sc - sj)))
# given each draw's own forecast of the US variables, the conditional forecast equals the
# unconditional one, for the first 100 draws
gap_own = 0.0
for r in range(100):
    A, Sig = res.A[r].reshape(k, n, order='F'), res.Sig[r]
    m_own = cond_forecast(A, Sig, ylag, mu_u[r][us].T, us, au)[0]
    gap_own = max(gap_own, np.max(np.abs(m_own - mu_u[r][au])))
print(f'\nagainst the conditional distribution of the joint forecast: largest gap {gap_joint:.1e}')
print(f"given each draw's own US forecast, against the unconditional forecast: largest gap "
      f'{gap_own:.1e}')
assert gap_joint < 1e-8 and gap_own < 1e-8, 'the conditional forecast fails a check'

# ---- the figure: the effect of the scenario on the Australian variables ----
fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.6))
hz = np.arange(H + 1)
for i, ax in enumerate(axes.ravel()):
    hb = bvt.util.shaded_band(hz, np.r_[0, qeff[0, i]], np.r_[0, qeff[2, i]], ax=ax)
    ax.plot(hz[[0, -1]], [0, 0], 'k-', lw=.5)
    hm, = ax.plot(hz, np.r_[0, qeff[1, i]], 'k', lw=1)
    ht, = ax.plot(hz, np.r_[0, eff_true[i]], 'k--', lw=1)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(hz[0], hz[-1])
    ax.set_title(names[au[i]], fontsize=10)
    ax.tick_params(labelsize=8)
    if i >= 2:
        ax.set_xlabel('quarters ahead', fontsize=9)
fig.legend([ht, hm, hb], ['true effect', 'posterior median', '90 percent credible band'],
           loc='lower center', ncols=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .06, 1, 1))
fig.savefig(os.path.join(HERE, 'fig_scenario.png'), dpi=150)
plt.close(fig)
