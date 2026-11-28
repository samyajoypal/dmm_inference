"""Explicit fixed-K T1--T4 restrictions and null-centred alternatives.

Component indices are zero based and refer to a declared labelled fit. They
must not be silently changed by sorting components inside an optimisation.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax


@dataclass(frozen=True)
class LinearConstraint:
    matrix: np.ndarray
    target: np.ndarray

    @property
    def df(self):
        return self.matrix.shape[0]

    def residual(self, theta):
        return self.matrix @ np.asarray(theta, dtype=float) - self.target


def linear_constraint(K, p, hypothesis, component=0):
    if (isinstance(K, bool) or isinstance(p, bool)
            or not isinstance(K, (int, np.integer)) or not isinstance(p, (int, np.integer))
            or K < 2 or p < 2):
        raise ValueError("These tests require integer K >= 2 and p >= 2.")
    if (isinstance(component, bool) or not isinstance(component, (int, np.integer))
            or not 0 <= component < K):
        raise ValueError("component must be a valid zero-based integer index.")
    q = K - 1 + K * p
    offset = K - 1
    if hypothesis == "T1":
        matrix = np.zeros((K - 1, q))
        for j in range(1, K):
            matrix[j - 1, offset:offset + p] = 1
            matrix[j - 1, offset + j * p:offset + (j + 1) * p] = -1
    elif hypothesis == "T2":
        matrix = np.eye(q)[:K - 1]
    elif hypothesis == "T3":
        matrix = np.zeros((p - 1, q))
        start = offset + component * p
        for m in range(1, p):
            matrix[m - 1, start] = 1
            matrix[m - 1, start + m] = -1
    elif hypothesis == "T4":
        start = offset + component * p
        matrix = np.eye(q)[start:start + p]
    else:
        raise ValueError("hypothesis must be T1, T2, T3, or T4.")
    target = np.ones(p) if hypothesis == "T4" else np.zeros(matrix.shape[0])
    return LinearConstraint(matrix, target)


def generating_parameters(pi, alpha, hypothesis, *, effect=0.0, component=0):
    """Return an interior DGP whose zero effect satisfies the specified null.

    T1 changes one precision from a common-precision null; T2 changes one
    weight logit from equal weights. T3 changes mean shape at fixed precision;
    T4 changes the first two alpha coordinates from an all-ones component.
    Unlike the legacy T1/T2 curves, effect=0 is always a null-generating model.
    These new effect scales are not labelled as reproductions of the old curves.
    """
    pi = np.array(pi, dtype=float, copy=True)
    alpha = np.array(alpha, dtype=float, copy=True)
    if alpha.ndim != 2 or pi.shape != (alpha.shape[0],):
        raise ValueError("pi and alpha have incompatible shapes.")
    K, p = alpha.shape
    linear_constraint(K, p, hypothesis, component)
    if (not np.all(np.isfinite(pi)) or not np.all(np.isfinite(alpha))
            or np.any(pi <= 0) or np.any(alpha <= 0)
            or not np.isclose(pi.sum(), 1, rtol=0, atol=1e-10)):
        raise ValueError("DGP parameters must be finite and interior.")
    if not np.isfinite(effect) or abs(effect) > 10:
        raise ValueError("effect must be finite with absolute value <= 10.")
    precision = alpha.sum(axis=1)
    if hypothesis == "T1":
        alpha = alpha / precision[:, None] * precision.mean()
        alpha[component] *= np.exp(effect)
    elif hypothesis == "T2":
        logits = np.zeros(K)
        logits[component] = effect
        pi = softmax(logits)
    elif hypothesis == "T3":
        shape = np.zeros(p)
        shape[:2] = [effect, -effect]
        alpha[component] = precision[component] * softmax(shape)
    elif hypothesis == "T4":
        alpha[component] = 1
        alpha[component, :2] = np.exp([effect, -effect])
    return pi, alpha


def sample_mixture(n, pi, alpha, *, seed):
    """Small reproducible sampling helper using only a local NumPy generator."""
    pi, alpha = np.asarray(pi, dtype=float), np.asarray(alpha, dtype=float)
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or not 1 <= n <= 5000:
        raise ValueError("Validation sample size must be an integer between 1 and 5000.")
    if (alpha.ndim != 2 or alpha.shape[1] < 2 or alpha.shape[1] > 50
            or pi.shape != (alpha.shape[0],) or np.any(alpha <= 0)
            or not np.all(np.isfinite(alpha)) or np.any(pi <= 0)
            or not np.all(np.isfinite(pi)) or not np.isclose(pi.sum(), 1, rtol=0, atol=1e-10)):
        raise ValueError("Invalid or unsupported validation DGP.")
    rng = np.random.default_rng(seed)
    labels = rng.choice(len(pi), size=n, p=pi)
    X = np.empty((n, alpha.shape[1]))
    for k in range(len(pi)):
        X[labels == k] = rng.dirichlet(alpha[k], size=int(np.sum(labels == k)))
    if np.any(X <= 0):
        raise ValueError("Dirichlet sampling underflow produced zeros; choose a safer validation DGP.")
    return X, labels
