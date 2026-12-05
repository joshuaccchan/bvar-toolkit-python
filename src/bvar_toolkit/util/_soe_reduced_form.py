import numpy as np


def soe_reduced_form(Bf, Bd, Sf, Om):
    """bvt.util.soe_reduced_form - the reduced form of a VAR with block exogeneity from its two
    blocks. Written for this toolkit.

      A, Sig = bvt.util.soe_reduced_form(Bf, Bd, Sf, Om)

    The VAR has n = nf + nd variables, the nf foreign ones first, and p lags. The foreign block is
    the VAR yf_t' = xf_t' Bf + uf_t', on the intercept and the foreign lags in xf_t. The domestic
    block is the regression yd_t' = (x_t', yf_t') Bd + e_t', on all lags and the current foreign
    variables, with e_t independent of uf_t.

      Bf  : (1 + nf*p) x nf coefficients of the foreign block, intercept first
      Bd  : (k + nf) x nd coefficients of the domestic block: on x_t = (1, y_{t-1}', ...,
            y_{t-p}')', k = 1 + n*p, then on the current foreign variables
      Sf  : nf x nf error covariance matrix of the foreign block
      Om  : nd x nd error covariance matrix of the domestic block
      A   : k x n reduced-form coefficients, in the layout of bvt.util.build_lags, with zeros on
            the domestic lags in the foreign equations
      Sig : n x n reduced-form error covariance matrix

    See:
    Zha, T. (1999). Block Recursion and Structural Vector Autoregressions. Journal of
    Econometrics, 90(2): 291-316.
    """
    Bf = np.asarray(Bf, dtype=float)
    Bd = np.asarray(Bd, dtype=float)
    Sf = np.atleast_2d(np.asarray(Sf, dtype=float))
    Om = np.atleast_2d(np.asarray(Om, dtype=float))
    if Bf.ndim == 1:
        Bf = Bf[:, None]
    if Bd.ndim == 1:
        Bd = Bd[:, None]
    nf, nd = Bf.shape[1], Bd.shape[1]
    n = nf + nd
    k = Bd.shape[0] - nf
    p = (k - 1) / n
    if p < 1 or p != int(p) or Bf.shape[0] != 1 + nf * p:
        raise ValueError(f'Bd must have 1 + n*p + nf rows and Bf 1 + nf*p, for n = {n} '
                         'variables and an integer p')
    p = int(p)
    if Sf.shape != (nf, nf) or Om.shape != (nd, nd):
        raise ValueError(f'Sf must be {nf} x {nf} and Om {nd} x {nd}')
    # the intercept and the foreign lags in x_t
    iff = np.concatenate([[0], (np.arange(1, nf + 1)[:, None] + n * np.arange(p)).ravel(order='F')])
    G0 = Bd[k:].T                              # the current foreign coefficients
    A = np.zeros((k, n))
    A[np.ix_(iff, np.arange(nf))] = Bf         # zeros for the domestic lags
    A[:, nf:] = Bd[:k] + A[:, :nf] @ G0.T
    Sig = np.block([[Sf, Sf @ G0.T], [G0 @ Sf, G0 @ Sf @ G0.T + Om]])
    return A, Sig
