"""Data-derived constrained starts for the original three-part power retry.

These are starting points only. The weighted complete-data Q objective is
not the observed restricted likelihood, which must still be optimized and
validated independently. No generating parameters or labels are used.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma, gammaln

from .likelihood import evaluate, validate_data, validate_parameters


def symmetric_q_initial(X, pi, alpha, *, source_component, component=0):
    """Return ``(pi0, alpha0, diagnostics)`` for a T3 constrained start.

    Responsibilities are computed under the supplied unconstrained fit.
    For the selected source cluster the symmetric row alpha=c*1 maximizes

      Q(c)/n_k = log Gamma(p*c) - p*log Gamma(c)
                 + (c-1) * sum_j weighted_mean(log X_j).

    Its strictly decreasing score is solved in log(c) over the unchanged
    log-alpha safeguards [-12,12]. A nonbracketed optimum is an explicit
    error; no clipped value or arithmetic-mean fallback is substituted.
    The source cluster is then swapped into the declared constrained slot.
    Every other parameter is preserved up to that documented permutation.
    """
    pi, alpha = validate_parameters(pi, alpha)
    K, p = alpha.shape
    X = validate_data(X, K)
    if K not in (2, 3) or p != 3 or X.shape[1] != p or len(X) > 3000:
        raise ValueError("Power initialisation is limited to K=2 or 3, p=3, n<=3000")
    for index, name in ((source_component, "source_component"), (component, "component")):
        if (isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
                or not 0 <= index < K):
            raise ValueError(f"{name} must be a valid integer component slot")
    gamma = evaluate(X, pi, alpha, with_information=False).responsibilities[:, source_component]
    effective_n = float(gamma.sum())
    if not np.isfinite(effective_n) or effective_n <= 0:
        raise ValueError("Selected cluster has no positive finite effective membership")
    weighted_log_sum = float(gamma @ np.log(X).sum(axis=1) / effective_n)
    if not np.isfinite(weighted_log_sum):
        raise ValueError("Nonfinite weighted log composition")

    def derivative(log_c):
        c = np.exp(log_c)
        return float(p * (digamma(p*c) - digamma(c)) + weighted_log_sum)

    low, high = -12., 12.
    score_low, score_high = derivative(low), derivative(high)
    if not (np.isfinite(score_low) and np.isfinite(score_high)
            and score_low > 0 and score_high < 0):
        raise ValueError("Symmetric Q optimum is not bracketed inside the original safeguards")
    log_c = float(brentq(derivative, low, high, xtol=1e-12,
                        rtol=8*np.finfo(float).eps, maxiter=100))
    c = float(np.exp(log_c))
    if not low + 1e-6 < log_c < high - 1e-6:
        raise ValueError("Symmetric Q optimum reaches an original safeguard boundary")

    def objective(value):
        return float(gammaln(p*value) - p*gammaln(value)
                     + (value-1)*weighted_log_sum)

    arithmetic_c = float(alpha[source_component].mean())
    q_arithmetic = objective(arithmetic_c)
    q_symmetric = objective(c)
    permutation = np.arange(K)
    permutation[component], permutation[source_component] = (
        permutation[source_component], permutation[component])
    pi0, alpha0 = pi[permutation].copy(), alpha[permutation].copy()
    alpha0[component] = c
    diagnostics = {
        "source": "full_fit_responsibility_weighted_symmetric_Q",
        "source_component": int(source_component), "component": int(component),
        "initial_permutation": permutation.tolist(),
        "effective_membership": effective_n,
        "weighted_log_composition_sum": weighted_log_sum,
        "log_c_bounds": [low, high], "log_c": log_c, "c": c,
        "score_per_effective_observation": derivative(log_c),
        "arithmetic_mean_projection_c": arithmetic_c,
        "Q_per_effective_observation_arithmetic_projection": q_arithmetic,
        "Q_per_effective_observation_symmetric_optimum": q_symmetric,
        "Q_improvement": effective_n*(q_symmetric-q_arithmetic),
        "interpretation": "Initialisation only; observed restricted likelihood still requires fitting.",
    }
    return pi0, alpha0, diagnostics
