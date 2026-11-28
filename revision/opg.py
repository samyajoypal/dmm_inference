"""Observation-score information in the validated reference coordinates.

This is the uncentred empirical outer product, sum_i s_i s_i', for the
*total* likelihood. It is neither the sample covariance of the scores nor a
sandwich covariance. Coordinates are (K-1 ALR weights, K*p raw alpha values).
The inverse is available only at full numerical column rank and positive
definiteness. No pseudoinverse, ridge, or eigenvalue clipping is applied.
"""

from __future__ import annotations

import numpy as np

from .inference import covariance_from_information
from .likelihood import _terms, validate_data, validate_parameters


def observation_scores(X, pi, alpha):
    """Return one observed-mixture score per row, with shape (N, K-1+K*p)."""
    pi, alpha = validate_parameters(pi, alpha)
    X = validate_data(X, len(pi))
    if X.shape[1] != alpha.shape[1]:
        raise ValueError("Data and alpha have different numbers of parts")
    _, gamma, component_scores = _terms(X, pi, alpha)
    eta = gamma[:, :-1] - pi[None, :-1]
    raw_alpha = (gamma[:, :, None] * component_scores).reshape(len(X), -1)
    result = np.column_stack((eta, raw_alpha))
    if not np.all(np.isfinite(result)):
        raise ValueError("Observation scores must be finite")
    return result


def information_diagnostics(scores):
    """Report SVD rank using NumPy's standard matrix-rank tolerance.

    Rank is checked on the N by q score matrix, before forming its Gram
    matrix, avoiding a squared-condition-number rank calculation.
    """
    scores = np.asarray(scores, dtype=float)
    if (scores.ndim != 2 or min(scores.shape) < 1
            or not np.all(np.isfinite(scores))):
        raise ValueError("Scores must be a nonempty finite N by q matrix")
    singular = np.linalg.svd(scores, compute_uv=False)
    tolerance = float(singular[0] * max(scores.shape) * np.finfo(float).eps)
    rank = int(np.count_nonzero(singular > tolerance))
    q = scores.shape[1]
    condition = float((singular[0] / singular[-1]) ** 2) if rank == q else None
    return {"observations": scores.shape[0], "parameters": q, "rank": rank,
            "rank_tolerance": tolerance, "full_column_rank": rank == q,
            "largest_score_singular_value": float(singular[0]),
            "smallest_score_singular_value": float(singular[-1]),
            "information_condition_number": condition if condition is None or np.isfinite(condition) else None,
            "definition": "sum of uncentred observation-score outer products; total likelihood"}


def opg_information(X, pi, alpha):
    """Return sum_i s_i s_i'; this matrix may be rank deficient."""
    scores = observation_scores(X, pi, alpha)
    return scores.T @ scores


def covariance_from_scores(scores):
    """Invert full-rank OPG; reject rank deficiency even if roundoff masks it."""
    scores = np.asarray(scores, dtype=float)
    diagnostics = information_diagnostics(scores)
    if not diagnostics["full_column_rank"]:
        raise ValueError("OPG observation-score matrix is rank deficient: "
                         f"rank {diagnostics['rank']} < {diagnostics['parameters']}")
    return covariance_from_information(scores.T @ scores)


def opg_covariance(X, pi, alpha):
    """Inverse OPG covariance in eta/raw-alpha coordinates, with rank checks."""
    return covariance_from_scores(observation_scores(X, pi, alpha))
