# How to Trace a Foreign Shock through a Small Open Economy

*Code: [`guide.py`](guide.py), with
[`bvt.models.var_soe`](../../src/bvar_toolkit/models/_var_soe.py),
[`bvt.structural.irf_redu`](../../src/bvar_toolkit/structural/_irf_redu.py),
[`bvt.structural.fevd`](../../src/bvar_toolkit/structural/_fevd.py) and
[`bvt.util.shaded_band`](../../src/bvar_toolkit/util/_shaded_band.py). Method:
[Gilchrist and Zakrajšek (2012)](https://github.com/joshuaccchan/bvar-toolkit/blob/main/CITING.md#gilchrist-and-zakrajšek-2012),
[Cushman and Zha (1997)](https://github.com/joshuaccchan/bvar-toolkit/blob/main/CITING.md#cushman-and-zha-1997),
[Zha (1999)](https://github.com/joshuaccchan/bvar-toolkit/blob/main/CITING.md#zha-1999) and
[Chan (2027)](https://github.com/joshuaccchan/bvar-toolkit/blob/main/CITING.md#chan-2027). Data:
[`soe_Q.csv`](../data/).
MATLAB version: [the same guide in bvar-toolkit](https://github.com/joshuaccchan/bvar-toolkit/tree/main/guides/soe_foreign_shock).*

[How to Estimate a VAR for a Small Open Economy](../soe_var/) treats Australia as the small open
economy and the US as the foreign economy. Its VAR has a foreign block of US variables and a
domestic block of Australian variables. Every US shock can move the Australian variables, and no
Australian shock moves a US variable. In this guide we trace one US shock through the eight
variables: a rise in the excess bond premium of Gilchrist and Zakrajšek (2012). They interpret
this rise as a contraction in the supply of credit.

As in the estimation guide, the true model is a VAR with block exogeneity fitted to US and
Australian data. We simulate a sample of 141 quarters from the true model, the same sample as in
the estimation guide. The true responses to the shock are then known, and the posterior can be
compared with them. We identify the shock recursively within the US block and compute its effects
for every draw from the posterior of that guide.

In the true model, a shock of one standard deviation raises the premium by 0.25 percentage points.
US GDP is 0.43 percent lower after a year. The Australian dollar depreciates by 1.83 percent in
the quarter of the shock, and Australian GDP is 0.14 percent lower after a year. In this sample,
the posterior bands contain the true responses of three of the eight variables at every horizon.
The posterior median puts Australian GDP 0.04 percent higher after a year, against a true fall of
0.14 percent.

To print the numbers and draw the figure first, run from the root of the repository, after
`pip install -e .`:

```
python guides/soe_foreign_shock/guide.py
```

## The Shock

The reduced-form errors $`\mathbf{u}_t`$ of the VAR have covariance matrix
$`\boldsymbol{\Sigma}`$. A recursive identification writes them as
$`\mathbf{u}_t = \mathbf{L}\boldsymbol{\varepsilon}_t`$. The matrix $`\mathbf{L}`$ is lower
triangular with $`\mathbf{L}\mathbf{L}' = \boldsymbol{\Sigma}`$, and the shocks
$`\boldsymbol{\varepsilon}_t`$ are independent with unit variances. The identifying assumption is
then the order of the variables. A shock can move the variables after it within the quarter. It
can move the variables before it only from the next quarter on.

Gilchrist and Zakrajšek (2012) estimate a VAR of eight US variables. They order the excess bond
premium after their measures of activity and inflation, and before the stock market return and the
interest rates. A shock to the premium then affects activity and inflation with a lag, and the
other variables can respond within the quarter. We keep this relative order in the smaller US
block: GDP growth, CPI inflation, the premium and the federal funds rate. The Australian variables
come after the US block. The shock can therefore move all four of them within the quarter, through
the matrix $`\mathbf{G}_0`$ of the estimation guide. An Australian shock has no effect on a US
variable at any horizon. The order excludes an effect within the quarter, and block exogeneity
excludes an effect at later horizons.

## Step 1: Compute the Responses to the Shocks

The function `responses` at the top of `guide.py` takes the Cholesky factor in the recursive order
and puts its rows back in the order of the data:

```python
def responses(A, Sig, ord, H):
    """the responses to shocks of one standard deviation identified recursively in the order
    ord: resp[i, j, h] is the response of variable i, in the order of the data, to shock j of
    that order after h quarters"""
    L = np.linalg.cholesky(Sig[np.ix_(ord, ord)])   # the impact matrix in the recursive order
    L[ord] = L.copy()                               # its rows back in the order of the data
    return bvt.structural.irf_redu(A[1:], L, H, Sig.shape[0])
```

Column $`j`$ of `L` contains the effects of shock $`j`$ on the eight variables within the quarter.
[`bvt.structural.irf_redu`](../../src/bvar_toolkit/structural/_irf_redu.py) then gives the effects
at later horizons: `resp[i, j, h]` is the response of variable $`i`$ to shock $`j`$ after $`h`$
quarters. A response is the difference between the path of a variable after the shock and its path
without the shock. The premium is the fourth column of the data and the third variable of the
recursive order, positions 3 and 2 counted from 0:

```python
ord = [0, 1, 3, 2, 4, 5, 6, 7]            # the recursive order: the premium before the funds rate
js = 2                                    # the premium shock in that order
ig = [0, 1, 4, 5, 7]                      # the variables in growth rates
```

Five variables enter as annualized growth rates: GDP growth and CPI inflation in both countries,
and the depreciation of the Australian dollar. Each is 400 times the change in the logarithm of a
level. The function `level` cumulates their responses and divides by four:

```python
x[ig] = np.cumsum(x[ig], axis=1) / 4
```

The result is the response of the level in log points times 100. It is close to the response in
percent when the response is small, and we report it in percent. The exchange rate is the number
of Australian dollars per US dollar, so a positive response is a depreciation of the Australian
dollar. The responses of the two interest rates and the premium stay in percentage points.

## Step 2: Compute the Responses for Every Draw

Each draw of the reduced form gives one set of responses, so the 10,000 draws of the estimation
guide give their posterior. [`bvt.models.var_soe`](../../src/bvar_toolkit/models/_var_soe.py)
takes them in one call, with the steps of that guide:

```python
res = bvt.models.var_soe(Yfull[:q0], Yfull[q0:], p, nus, lev=lev, c3=c3, nsim=R, rng=rng)
```

As in that guide, the marginal likelihood of the sample is largest at $`c_1 = 0.043`$. Each row
of `res.A` and of `res.Sig` contains one draw:

```python
for r in range(R):
    resp = responses(res.A[r].reshape(k, n, order='F'), res.Sig[r], ord, H)
    irf_d[:, :, r] = level(resp[:, js, :], ig)
    share = bvt.structural.fevd(resp)
    fev_d[:, r] = share[:, js, 7]                       # the premium shock, 8 quarters ahead
    us_au = max(us_au, np.max(np.abs(resp[np.ix_(us, au)])))   # US variables, Australian shocks
# the median and the 90 percent band; 'hazen' is the definition of MATLAB's quantile
qirf = np.quantile(irf_d, [.05, .5, .95], axis=2, method='hazen')
```

The table gives the responses to a shock of one standard deviation in the true model. Its last
column gives the posterior median after four quarters, with the pointwise 90 percent band.

| Response of | True, on impact | True, 4 quarters | True, 8 quarters | Posterior, 4 quarters |
|---|---|---|---|---|
| Excess bond premium, points | 0.25 | 0.11 | 0.00 | 0.07 (0.02, 0.14) |
| US GDP, percent | 0.00 | -0.43 | -0.49 | -0.30 (-0.45, -0.16) |
| US CPI, percent | 0.00 | -0.09 | -0.19 | -0.23 (-0.38, -0.10) |
| Federal funds rate, points | 0.02 | -0.16 | -0.26 | -0.23 (-0.37, -0.10) |
| Australian dollar, percent | 1.83 | 1.58 | 0.36 | 1.62 (0.31, 3.07) |
| Australian GDP, percent | 0.00 | -0.14 | -0.11 | 0.04 (-0.16, 0.25) |
| Australian CPI, percent | 0.06 | 0.17 | 0.14 | 0.05 (-0.14, 0.24) |
| Australian interest rate, points | 0.05 | -0.15 | -0.16 | -0.04 (-0.30, 0.21) |

We note three results in the true model. First, US activity falls and US monetary policy eases. US
GDP is 0.43 percent lower after a year, and the federal funds rate is 0.26 points lower after two
years. Second, the Australian dollar is 1.83 percent weaker on impact and 2.48 percent weaker
after two quarters. The depreciation is temporary: after two years the dollar is 0.36 percent
weaker than on the path without the shock. Third, the effect on Australian activity is small.
Australian GDP is 0.14 percent lower after a year, a third of the fall in US GDP. The Australian
interest rate is 0.15 points lower.

The posterior from the sample of 141 quarters agrees with the true model for three variables
(Figure 1). Its bands contain the true responses of US GDP, the Australian dollar and the
Australian interest rate at all 21 horizons. It differs most for Australian GDP and US CPI. The
posterior median response of Australian GDP is positive at every horizon, 0.04 percent after a
year. The true response is -0.14 percent. The band misses the true response only after two
quarters. The posterior median response of US CPI after a year is -0.23 percent, and the true
response is -0.09 percent. The band lies below the true response after three and four quarters.
The bands also miss the true responses of the federal funds rate on impact, and of the premium and
Australian CPI after one quarter.

![The responses to a shock to the excess bond premium](fig_responses.png)

*Figure 1: The responses to a shock of one standard deviation to the US excess bond premium, in
the true model and in the posterior from the sample. The bands are pointwise 90 percent bands.
GDP, the CPI and the Australian dollar are in percent of their levels, and a positive response of
the dollar is a depreciation. The interest rates and the premium are in percentage points.*

## Step 3: Measure How Much the Shock Explains

The shock is one of eight. Its share of the forecast error variance of variable $`i`$ over eight
quarters is a ratio. The numerator is the sum of its squared responses over horizons 0 to 7. The
denominator is the same sum over all eight shocks. The shares refer to the variables as they enter
the VAR. [`bvt.structural.fevd`](../../src/bvar_toolkit/structural/_fevd.py) computes these
shares at every horizon from the responses to all eight shocks. The loop of Step 2 keeps those of
the premium shock eight quarters ahead.

| Variable | True share, percent | Posterior median and 90 percent band |
|---|---|---|
| US GDP growth | 16.2 | 12.5 (5.7, 22.1) |
| US CPI inflation | 4.9 | 7.0 (2.3, 15.1) |
| Federal funds rate | 7.1 | 15.8 (3.4, 33.4) |
| Excess bond premium | 79.4 | 75.5 (62.2, 86.2) |
| Australian GDP growth | 1.9 | 3.4 (1.0, 8.2) |
| Australian CPI inflation | 1.8 | 3.4 (1.0, 8.9) |
| Australian interest rate | 1.8 | 1.5 (0.2, 9.0) |
| Depreciation of the Australian dollar | 15.2 | 17.7 (10.4, 26.1) |

In the true model the shock explains 16.2 percent of the variance for US GDP growth and 15.2
percent for the depreciation of the Australian dollar. It explains less than 2 percent for each of
the other Australian variables. The posterior medians of these small shares exceed the true values
for Australian GDP and CPI, and all three bands reach above 8 percent. A share cannot be negative,
so its posterior is skewed to the right when the true share is close to zero.

## How We Check It

<details>
<summary>A simulation of the VAR, the other order and the Australian shocks</summary>

The responses of the true model equal a simulation of the VAR after the shock, with every other
shock at zero, to within 1.1e-15.

The order of the premium and the federal funds rate matters little. With the premium after the
funds rate, the largest change in a true response is 0.09, for the Australian dollar in percent.

No Australian shock moves a US variable. The responses of the four US variables to the four
Australian shocks are exactly zero at every horizon in all 10,000 draws.

</details>

## Adapt It Yourself

A scenario often fixes the size of the shock: a rise of one percentage point in the premium, say.
Which lines of `guide.py` change?

<details>
<summary>Answer</summary>

Divide the responses of each draw by its own response of the premium on impact, and then take the
quantiles:

```python
irf_pp = irf_d / irf_d[3, 0]              # each draw divided by its response of the premium
qpp = np.quantile(irf_pp, [.05, .5, .95], axis=2, method='hazen')
```

The size of a shock of one standard deviation differs across the draws. Dividing the bands of Step
2 by one number would ignore that uncertainty. After four quarters, a rise of one point in the
premium lowers US GDP by 1.20 percent. The 90 percent band runs from 0.64 to 1.81. In the true
model the fall is 1.70 percent. Australian GDP is 0.15 percent higher, against a fall of 0.56 in
the true model. Its band runs from a fall of 0.64 percent to a rise of 1.00 percent.

</details>

## Next

[How to Forecast a Small Open Economy under a Foreign Scenario](../soe_conditional_forecast/)
forecasts the Australian variables given a path for the US variables.
[Can I Use Many Sign Restrictions in My Large VAR?](../../tutorials/sign_restrictions/) identifies
shocks by the signs of their effects, with no assumption about their order.

## Using This Method in Your Research

The recursive identification of a shock to the excess bond premium follows Gilchrist and Zakrajšek
(2012). The VAR with block exogeneity follows Cushman and Zha (1997), and the posterior draws
block by block follow Zha (1999). Chan (2027) gives a textbook treatment of the natural conjugate
prior. [`CITING.md`](https://github.com/joshuaccchan/bvar-toolkit/blob/main/CITING.md) lists the
paper behind each function of the toolkit and how to cite the toolkit itself.

## References

Chan, J. C. C. (2027). *Bayesian Macroeconometrics: Methods and Applications*. Chapman &
Hall/CRC. [Code repository](https://github.com/joshuaccchan/bayesian-macroeconometrics)

Cushman, D. O. and Zha, T. (1997). Identifying Monetary Policy in a Small Open Economy under
Flexible Exchange Rates. *Journal of Monetary Economics*, 39(3): 433-448.
[doi:10.1016/S0304-3932(97)00029-9](https://doi.org/10.1016/S0304-3932(97)00029-9)

Gilchrist, S. and Zakrajšek, E. (2012). Credit Spreads and Business Cycle Fluctuations. *American
Economic Review*, 102(4): 1692-1720.
[doi:10.1257/aer.102.4.1692](https://doi.org/10.1257/aer.102.4.1692)

Zha, T. (1999). Block Recursion and Structural Vector Autoregressions. *Journal of Econometrics*,
90(2): 291-316. [doi:10.1016/S0304-4076(98)00045-1](https://doi.org/10.1016/S0304-4076(98)00045-1)
