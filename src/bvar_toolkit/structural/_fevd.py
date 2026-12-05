import numpy as np


def fevd(response):
    """bvt.structural.fevd - forecast error variance decomposition: the share of each variable's
    h-step-ahead forecast error variance due to each structural shock. Written for this toolkit.

      share = bvt.structural.fevd(response)

      response : n x n x H impulse responses to all n shocks, response[:, :, h] at horizon h, as
                 bvt.structural.irf_redu returns them for an impact matrix L with L @ L.T the
                 error covariance. A fourth dimension may hold posterior draws
      share    : the same shape as response; share[i, j, h] is the fraction of the
                 (h+1)-step-ahead forecast error variance of variable i due to shock j, and
                 share[i, :, h] sums to one

    The h-step-ahead forecast error variance of variable i is the sum of its squared responses to
    all shocks at horizons 0 to h-1. This sum equals the variance of the VAR only when response
    holds all n shocks of an impact matrix with L @ L.T equal to the error covariance, so a
    response with fewer columns is refused. In a VAR with stochastic volatility, pass the
    responses for the impact matrix of the period of interest.
    """
    response = np.asarray(response, dtype=float)
    n = response.shape[0]
    if response.ndim < 2 or response.shape[1] != n:
        ncol = response.shape[1] if response.ndim >= 2 else 1
        raise ValueError(f'response must hold all n = {n} shocks, not {ncol}')
    if response.ndim == 2:                   # a single horizon
        return fevd(response[:, :, None])[:, :, 0]
    mse = np.cumsum(response**2, axis=2)     # mse[i, j, h]: squared responses over horizons 0 to h
    return mse / np.sum(mse, axis=1, keepdims=True)
