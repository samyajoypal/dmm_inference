"""Small, independent reference calculations for a Dirichlet mixture.

Inference coordinates are ``(eta, alpha.ravel())``, where eta is the ALR of
the mixing weights with the last weight as reference. Alpha is *not* logged
in these coordinates. No clipping, zero replacement, or covariance repair is
performed here. This module intentionally does not import fmvmm.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import digamma, gammaln, logsumexp, polygamma


MAX_PARTS = 50
MAX_PARAMETERS = 300
MAX_OBSERVATIONS = 10000  # Original low-dimensional consistency study.


@dataclass(frozen=True)
class LikelihoodEvaluation:
    log_likelihood: float
    score: np.ndarray
    information: np.ndarray | None
    responsibilities: np.ndarray


def validate_data(X, K):
    """Validate the deliberately bounded reference calculation domain."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 2:
        raise ValueError("X must be a nonempty n by p matrix with p >= 2")
    if isinstance(K, (bool, np.bool_)) or not isinstance(K, (int, np.integer)) or K < 1:
        raise ValueError("K must be a positive integer")
    n, p = X.shape
    if p > MAX_PARTS or (K - 1) + K * p > MAX_PARAMETERS or n > MAX_OBSERVATIONS:
        raise ValueError(
            "Reference fitter is limited to p <= 50, (K-1)+K*p <= 300, n <= 10000"
        )
    if not np.all(np.isfinite(X)) or np.any(X <= 0):
        raise ValueError("X must contain finite, strictly positive compositions")
    if not np.allclose(X.sum(axis=1), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("Each row of X must sum to one; data are not renormalised")
    return X


def validate_parameters(pi, alpha):
    pi = np.asarray(pi, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    if pi.ndim != 1 or alpha.ndim != 2 or alpha.shape[0] != pi.size:
        raise ValueError("pi must have shape (K,) and alpha must have shape (K,p)")
    if not np.all(np.isfinite(pi)) or np.any(pi <= 0):
        raise ValueError("All mixing weights must be finite and positive")
    if not np.isclose(pi.sum(), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("Mixing weights must sum to one")
    if not np.all(np.isfinite(alpha)) or np.any(alpha <= 0):
        raise ValueError("All Dirichlet parameters must be finite and positive")
    return pi, alpha


def theta_from_parameters(pi, alpha):
    """Return raw inference coordinates, retaining the supplied labels."""
    pi, alpha = validate_parameters(pi, alpha)
    return np.concatenate((np.log(pi[:-1] / pi[-1]), alpha.ravel()))


def parameters_from_theta(theta, K, p):
    theta = np.asarray(theta, dtype=float)
    if theta.shape != ((K - 1) + K * p,) or not np.all(np.isfinite(theta)):
        raise ValueError("Invalid inference-coordinate vector")
    logits = np.r_[theta[: K - 1], 0.0]
    pi = np.exp(logits - logsumexp(logits))
    alpha = theta[K - 1 :].reshape(K, p)
    return validate_parameters(pi, alpha)


def _terms(X, pi, alpha):
    logx = np.log(X)
    component_log_density = (
        logx @ (alpha - 1.0).T
        + gammaln(alpha.sum(axis=1))
        - gammaln(alpha).sum(axis=1)
    )
    weighted = component_log_density + np.log(pi)
    normaliser = logsumexp(weighted, axis=1)
    gamma = np.exp(weighted - normaliser[:, None])
    A = logx[:, None, :] + digamma(alpha.sum(axis=1))[None, :, None] - digamma(alpha)[None, :, :]
    return normaliser, gamma, A


def log_likelihood(X, pi, alpha):
    pi, alpha = validate_parameters(pi, alpha)
    X = validate_data(X, len(pi))
    if X.shape[1] != alpha.shape[1]:
        raise ValueError("Data and alpha have different numbers of parts")
    normaliser, _, _ = _terms(X, pi, alpha)
    return float(normaliser.sum())


def evaluate(X, pi, alpha, *, with_information=True):
    """Exact observed log likelihood, score and (optionally) Louis matrix.

    The matrix is the negative Hessian of the observed log likelihood, without
    replacing negative eigenvalues. It need not be positive definite away from
    a regular local maximum.
    """
    pi, alpha = validate_parameters(pi, alpha)
    X = validate_data(X, len(pi))
    n, p = X.shape
    K = len(pi)
    if alpha.shape[1] != p:
        raise ValueError("Data and alpha have different numbers of parts")
    normaliser, gamma, A = _terms(X, pi, alpha)
    score_eta = gamma[:, : K - 1].sum(axis=0) - n * pi[: K - 1]
    score_alpha = np.einsum("nk,nkp->kp", gamma, A)
    U = np.r_[score_eta, score_alpha.ravel()]
    if not with_information:
        return LikelihoodEvaluation(float(normaliser.sum()), U, None, gamma)

    offset = K - 1
    I = np.zeros((offset + K * p, offset + K * p))
    weights = pi[:offset]
    g = gamma[:, :offset]
    I[:offset, :offset] = (
        n * (np.diag(weights) - np.outer(weights, weights))
        - np.diag(g.sum(axis=0)) + g.T @ g
    )
    for j in range(K):
        block_j = slice(offset + j * p, offset + (j + 1) * p)
        complete = gamma[:, j].sum() * (
            np.diag(polygamma(1, alpha[j])) - polygamma(1, alpha[j].sum())
        )
        missing = np.einsum("n,np,nq->pq", gamma[:, j] * (1 - gamma[:, j]), A[:, j], A[:, j])
        I[block_j, block_j] = complete - missing
        for r in range(offset):
            cov_indicator = gamma[:, r] * ((1.0 if r == j else 0.0) - gamma[:, j])
            cross = -(cov_indicator[:, None] * A[:, j]).sum(axis=0)
            I[r, block_j] = cross
            I[block_j, r] = cross
        for l in range(j + 1, K):
            block_l = slice(offset + l * p, offset + (l + 1) * p)
            cross = np.einsum("n,np,nq->pq", gamma[:, j] * gamma[:, l], A[:, j], A[:, l])
            I[block_j, block_l] = cross
            I[block_l, block_j] = cross.T
    return LikelihoodEvaluation(float(normaliser.sum()), U, I, gamma)


def score(X, pi, alpha):
    return evaluate(X, pi, alpha, with_information=False).score


def observed_information(X, pi, alpha):
    return evaluate(X, pi, alpha).information


def responsibilities(X, pi, alpha):
    return evaluate(X, pi, alpha, with_information=False).responsibilities
