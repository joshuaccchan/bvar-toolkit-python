"""The natural conjugate prior: the closed-form marginal likelihood, the VAR with independent
draws, the VAR for a small open economy and the reduced form of its two blocks, compared with
MATLAB draw for draw and checked against identities of their own."""

import numpy as np
import pytest
from scipy import stats

import bvar_toolkit as bvt
from conftest import cases, check, close, fixtures, outputs, run

ML = fixtures('ml')
MO = fixtures('models')
UT = fixtures('util')
FIELDS = ('c1', 'lml', 's2', 'VA', 'B0', 'A', 'Sig')


def positions(*names):
    """An adapter turning the integer settings into integers and the MATLAB positions of the
    options names into positions counted from 0."""
    def adapt(args, kwargs):
        for i in range(2, len(args)):
            args[i] = int(args[i])
        for f in names:
            if f in kwargs:
                kwargs[f] = np.atleast_1d(np.asarray(kwargs[f], dtype=int)) - 1
        if 'nsim' in kwargs:
            kwargs['nsim'] = int(kwargs['nsim'])
        return args, kwargs
    return adapt


@pytest.mark.parametrize('case', cases(ML, 'ncp'))
def test_ncp(case):
    check(bvt.ml.ncp, case)


@pytest.mark.parametrize('case', cases(ML, 'ncp'))
def test_ncp_is_bayes_theorem(case):
    """log p(Y) = log p(Y | B, Sig) + log p(B, Sig) - log p(B, Sig | Y) at two points."""
    Y, X, VA, nu0, S0, *rest = [np.asarray(a, dtype=float) for a in case_inputs(case)]
    T, n = Y.shape
    B0 = rest[0] if rest else np.zeros((X.shape[1], n))
    lml, Bhat, K, Shat = bvt.ml.ncp(Y, X, VA, float(nu0), S0, *rest)
    for B, Sig in ((Bhat, Shat / (nu0 + T + n + 1)), (Bhat + .01, S0 / nu0 + .02 * np.eye(n))):
        loglik = stats.multivariate_normal(np.zeros(n), Sig).logpdf(Y - X @ B).sum()
        prior = (stats.matrix_normal(B0, np.diag(VA), Sig).logpdf(B)
                 + stats.invwishart(float(nu0), S0).logpdf(Sig))
        post = (stats.matrix_normal(Bhat, np.linalg.inv(K), Sig).logpdf(B)
                + stats.invwishart(float(nu0) + T, Shat).logpdf(Sig))
        assert abs(loglik + prior - post - lml) < 1e-8


def case_inputs(case):
    return [case[f'in{i}'] for i in range(1, int(case['nin']) + 1)]


def compare(res, ml):
    """Compare the fields of a result with MATLAB's. loadmat drops the shape of an empty
    array, so the draws of a run with nsim = 0 are checked for their shape instead."""
    for f in FIELDS:
        if np.size(ml[f]) == 0:
            n = res.Sig.shape[1]
            assert res.A.shape == (0, res.VA.size * n) and res.Sig.shape == (0, n, n)
        else:
            close(res[f], ml[f])


@pytest.mark.parametrize('case', cases(MO, 'var_ncp'))
def test_var_ncp(case):
    res, = run(bvt.models.var_ncp, case, positions('lev', 'omit'))
    ml, = outputs(case)
    compare(res, ml)


def test_var_ncp_chooses_the_maximum_and_omits_rows():
    """The chosen c1 maximizes the log marginal likelihood of bvt.ml.ncp, and the rows left out
    are missing from the likelihood while they remain lags of the rows after them."""
    case = cases(MO, 'var_ncp')[0]
    Y0, Y = case['in1'], case['in2']
    p, n = 2, Y.shape[1]
    res = bvt.models.var_ncp(Y0, Y, p, lev=[1], nsim=0)
    _, Z = bvt.util.build_lags(np.vstack([Y0[-p:], Y]), p)
    s2 = bvt.priors.resid_var_ar4(Y0, Y)

    def lml(c1, keep=slice(None)):
        VA = np.concatenate([[100], np.kron(1 / np.arange(1, p + 1)**2, c1 / s2)])
        B0 = np.zeros((1 + n * p, n))
        B0[2, 1] = 1
        return bvt.ml.ncp(Y[keep], Z[keep], VA, n + 2, np.diag(s2), B0)[0]
    close(res.lml, lml(res.c1), 1e-12)
    assert res.lml >= lml(1.01 * res.c1) and res.lml >= lml(res.c1 / 1.01)
    keep = np.setdiff1d(np.arange(Y.shape[0]), [4, 30])
    res2 = bvt.models.var_ncp(Y0, Y, p, lev=[1], c1=.05, omit=[4, 30], nsim=0)
    close(res2.lml, lml(.05, keep), 1e-12)
    res3 = bvt.models.var_ncp(Y0, Y, p, lev=[1], c1=.05, omit=[], nsim=2, rng=3)
    res4 = bvt.models.var_ncp(Y0, Y, p, lev=[1], c1=.05, nsim=2, rng=3)
    assert np.array_equal(res3.A, res4.A) and res3.lml == res4.lml


@pytest.mark.parametrize('case', cases(MO, 'var_soe'))
def test_var_soe(case):
    res, = run(bvt.models.var_soe, case, positions('lev'))
    ml, = outputs(case)
    compare(res, ml)


def test_var_soe_keeps_the_domestic_lags_out_of_the_foreign_equations():
    case = cases(MO, 'var_soe')[0]
    Y0, Y = case['in1'], case['in2']
    p, nf, n = 2, 2, Y.shape[1]
    res = bvt.models.var_soe(Y0, Y, p, nf, nsim=3, rng=5)
    dom_lags = [1 + lag * n + j for lag in range(p) for j in range(nf, n)]
    for a in res.A:
        A = a.reshape(1 + n * p, n, order='F')
        assert np.all(A[dom_lags, :nf] == 0)


@pytest.mark.parametrize('case', cases(UT, 'soe_reduced_form'))
def test_soe_reduced_form(case):
    check(bvt.util.soe_reduced_form, case)


@pytest.mark.parametrize('case', cases(UT, 'soe_reduced_form'))
def test_soe_reduced_form_is_the_projection(case):
    """The domestic block is the projection of the domestic errors on the foreign ones."""
    Bf, Bd, Sf, Om = [np.atleast_2d(np.asarray(a, dtype=float)) for a in case_inputs(case)]
    Bf = Bf.T if Bf.shape[0] == 1 else Bf
    A, Sig = bvt.util.soe_reduced_form(Bf, Bd, Sf, Om)
    nf = Sf.shape[0]
    k = A.shape[0]
    G0 = Bd[k:].T
    close(Sig[:nf, :nf], Sf, 1e-14)
    close(Sig[nf:, nf:] - G0 @ Sig[:nf, nf:], Om, 1e-12)
    close(A[:, nf:] - A[:, :nf] @ G0.T, Bd[:k], 1e-12)
