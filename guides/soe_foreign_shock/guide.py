"""guide - the code of guides/soe_foreign_shock/README.md: the responses of the VAR of
guides/soe_var to a shock to the US excess bond premium, identified recursively in the US
block. Section 4 and the function responses above it are the code to adapt. Saves
fig_responses.png next to this file.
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
names = ['US GDP', 'US CPI', 'federal funds rate', 'excess bond premium', 'AU GDP', 'AU CPI',
         'AU interest rate', 'Australian dollar']


def responses(A, Sig, ord, H):
    """the responses to shocks of one standard deviation identified recursively in the order
    ord: resp[i, j, h] is the response of variable i, in the order of the data, to shock j of
    that order after h quarters"""
    L = np.linalg.cholesky(Sig[np.ix_(ord, ord)])   # the impact matrix in the recursive order
    L[ord] = L.copy()                               # its rows back in the order of the data
    return bvt.structural.irf_redu(A[1:], L, H, Sig.shape[0])


def level(x, ig):
    """the responses of the variables in rows ig, which are 400 times log differences, as
    responses of the level in log points times 100"""
    x = x.copy()
    x[ig] = np.cumsum(x[ig], axis=1) / 4
    return x


# ---- 1. the true model of guides/soe_var: the VAR with block exogeneity fitted to the data ----
D = pd.read_csv(os.path.join(os.path.dirname(HERE), 'data', 'soe_Q.csv'),
                float_precision='round_trip')
data = D.iloc[:, 1:9].to_numpy()          # 1984Q1-2019Q4: the US block, then Australia
nus = 4
nau = 4
n = nus + nau
us = np.arange(nus)
au = np.arange(nus, n)
lev = [2, 3, 6]                           # the variables in levels: the two rates and the premium
c3 = 10**2                                # the intercepts
p = 3                                     # the lag length of guides/soe_var
Y, Z = bvt.util.build_lags(data, p)       # x_t = (1, y_{t-1}', ..., y_{t-p}')'
T, k = Z.shape
ius = np.concatenate([[0], (1 + us[:, None] + n * np.arange(p)).ravel(order='F')])  # US lags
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
Yfull = bvt.util.simulate_var(Atrue, Sigtrue, T + q0, rng=rng)[0]  # the presample, then y_1, ...

# ---- 3. draws from the posterior of the two blocks, as in guides/soe_var ----
R = 10000
res = bvt.models.var_soe(Yfull[:q0], Yfull[q0:], p, nus, lev=lev, c3=c3, nsim=R, rng=rng)

# ---- 4. the responses to a shock to the excess bond premium: the code to adapt ----
H = 21                                    # horizons 0 to 20
ord = [0, 1, 3, 2, 4, 5, 6, 7]            # the recursive order: the premium before the funds rate
js = 2                                    # the premium shock in that order
ig = [0, 1, 4, 5, 7]                      # the variables in growth rates
resp_true = responses(Atrue, Sigtrue, ord, H)            # all shocks of the true model
irf_true = level(resp_true[:, js, :], ig)
share = bvt.structural.fevd(resp_true)                   # variance shares at every horizon
fev_true = share[:, js, 7]                               # the premium shock, 8 quarters ahead
irf_d = np.zeros((n, H, R))
fev_d = np.zeros((n, R))
us_au = 0.0
for r in range(R):
    resp = responses(res.A[r].reshape(k, n, order='F'), res.Sig[r], ord, H)
    irf_d[:, :, r] = level(resp[:, js, :], ig)
    share = bvt.structural.fevd(resp)
    fev_d[:, r] = share[:, js, 7]                       # the premium shock, 8 quarters ahead
    us_au = max(us_au, np.max(np.abs(resp[np.ix_(us, au)])))   # US variables, Australian shocks
# the median and the 90 percent band; 'hazen' is the definition of MATLAB's quantile
qirf = np.quantile(irf_d, [.05, .5, .95], axis=2, method='hazen')
qfev = np.quantile(fev_d, [.05, .5, .95], axis=1, method='hazen')

# ---- 5. a shock of one percentage point: the adaptation ----
irf_pp = irf_d / irf_d[3, 0]              # each draw divided by its response of the premium
qpp = np.quantile(irf_pp, [.05, .5, .95], axis=2, method='hazen')
irf_pp_true = irf_true / irf_true[3, 0]

# ---- the results ----
show = [0, 4, 8, 20]
print(f'\nthe sample: c1 = {res.c1:.3f}; a shock of one standard deviation raises the premium '
      f'by {irf_true[3, 0]:.2f}')
print('responses after 0, 4, 8 and 20 quarters: true | posterior median (90% band); GDP, CPI '
      'and the dollar in percent of the level')
for i in range(n):
    print(f'  {names[i]:<20s}' + ''.join(
        f' {irf_true[i, h]:6.2f} | {qirf[1, i, h]:6.2f} ({qirf[0, i, h]:6.2f}, '
        f'{qirf[2, i, h]:6.2f})' for h in show))
hpk = int(np.argmax(irf_true[7]))
print(f'the true response of the dollar peaks at {irf_true[7, hpk]:.2f} after {hpk} quarters')
out = (irf_true < qirf[0]) | (irf_true > qirf[2])        # true responses outside the band
print(f'horizons, of {H}, at which the band misses the true response, by variable: '
      f'{out.sum(axis=1).tolist()}')
for i in np.flatnonzero(out.any(axis=1)):
    print(f'  {names[i]:<20s} after {np.flatnonzero(out[i]).tolist()} quarters')
print('\nshare of the 8-quarter forecast error variance due to the shock, percent:')
for i in range(n):
    print(f'  {names[i]:<20s} true {100 * fev_true[i]:5.1f} | posterior median '
          f'{100 * qfev[1, i]:5.1f} ({100 * qfev[0, i]:5.1f}, {100 * qfev[2, i]:5.1f})')
print('\na shock of one point to the premium, after 4 quarters: true | median (band)')
for i in [0, 7, 4]:
    print(f'  {names[i]:<20s} {irf_pp_true[i, 4]:6.2f} | {qpp[1, i, 4]:6.2f} '
          f'({qpp[0, i, 4]:6.2f}, {qpp[2, i, 4]:6.2f})')

# ---- the checks ----
# the responses of the true model against a simulation of the VAR after the shock
L = np.linalg.cholesky(Sigtrue[np.ix_(ord, ord)])
L[ord] = L.copy()
ysim = np.zeros((H + p, n))
ysim[p] = L[:, js]
for h in range(1, H):
    ysim[p + h] = ysim[h:p + h][::-1].ravel() @ Atrue[1:]
gap_sim = np.max(np.abs(resp_true[:, js, :] - ysim[p:].T))
# the other order of the premium and the funds rate
resp_alt = responses(Atrue, Sigtrue, list(range(n)), H)  # the premium after the funds rate
irf_alt = level(resp_alt[:, 3, :], ig)
gap_ord = np.max(np.abs(irf_alt - irf_true), axis=1)
print(f'\nresponses against a simulation of the VAR: largest gap {gap_sim:.1e}')
print('the premium ordered after the funds rate: largest change in a response, by variable:')
print(f'  {np.round(gap_ord, 2).tolist()}')
print(f'responses of the US variables to the Australian shocks, largest over the draws: '
      f'{us_au:.1e}')
assert gap_sim < 1e-10 and us_au == 0, 'the responses fail a check'

# ---- the figure: the responses to the shock, the posterior against the true model ----
fig, axes = plt.subplots(2, 4, figsize=(9, 4.6))
hz = np.arange(H)
for ax, i in zip(axes.ravel(), [3, 0, 1, 2, 7, 4, 5, 6]):
    hb = bvt.util.shaded_band(hz, qirf[0, i], qirf[2, i], ax=ax)
    ax.plot(hz[[0, -1]], [0, 0], 'k-', lw=.5)
    hm, = ax.plot(hz, qirf[1, i], 'k', lw=1)
    ht, = ax.plot(hz, irf_true[i], 'k--', lw=1)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(hz[0], hz[-1])
    ax.set_title(names[i], fontsize=10)
    ax.tick_params(labelsize=8)
    if i >= 4:
        ax.set_xlabel('quarters after the shock', fontsize=8)
fig.legend([ht, hm, hb], ['true response', 'posterior median', '90 percent band'],
           loc='lower center', ncols=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .06, 1, 1))
fig.savefig(os.path.join(HERE, 'fig_responses.png'), dpi=150)
plt.close(fig)
