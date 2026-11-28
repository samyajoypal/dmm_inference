"""Validated local likelihood inference for the revision experiments.

Coordinates are ``theta = (eta[0:K-1], alpha.ravel())``, with the last
mixture component the ALR reference. These helpers assume an interior, locally
regular fixed-K model. They do not supply a reference law for component-number
tests, boundary hypotheses, or post-model-selection inference.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import expit, logit, xlogy
from scipy.stats import chi2, norm


@dataclass(frozen=True)
class TestResult:
    stat: float
    df: int
    pvalue: float


def _vector(value, name):
    value = np.asarray(value, dtype=float)
    if value.ndim != 1 or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be a finite one-dimensional array")
    return value


def _spd_factor(value, name):
    matrix = np.asarray(value, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError(f"{name} must be a nonempty square matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} must be symmetric")
    matrix = (matrix + matrix.T) / 2.0
    try:
        factor = cho_factor(matrix, lower=True, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{name} must be positive definite") from exc
    return matrix, factor


def _constraints(value, dimension):
    jacobian = np.asarray(value, dtype=float)
    if jacobian.ndim != 2 or jacobian.shape[1] != dimension:
        raise ValueError("constraint_jacobian has the wrong shape")
    if not np.all(np.isfinite(jacobian)) or not jacobian.shape[0]:
        raise ValueError("constraint_jacobian must be finite and nonempty")
    if np.linalg.matrix_rank(jacobian) != jacobian.shape[0]:
        raise ValueError("constraint_jacobian must have full row rank")
    return jacobian


def _quadratic_result(vector, matrix, name="constraint covariance"):
    _, factor = _spd_factor(matrix, name)
    stat = float(vector @ cho_solve(factor, vector, check_finite=False))
    if not np.isfinite(stat) or stat < 0:
        raise ValueError("test statistic must be finite and nonnegative")
    df = vector.size
    return TestResult(stat, df, float(chi2.sf(stat, df)))


def covariance_from_information(information):
    """Invert a symmetric positive-definite information matrix without a pinv."""
    matrix, factor = _spd_factor(information, "information")
    covariance = cho_solve(factor, np.eye(matrix.shape[0]), check_finite=False)
    return (covariance + covariance.T) / 2.0


def score_test(score, information, constraint_jacobian, *, tangent_tolerance=1e-5):
    """Efficient score test for a smooth equality-constrained null fit.

    All arguments must be evaluated at the *same feasible null estimate*. With
    H the full-row-rank constraint Jacobian, set v = H I^{-1} U and compute
    v' (H I^{-1} H')^{-1} v. Degrees of freedom equal rank(H).

    The information-whitened score must have negligible projection onto the
    null tangent space. ``tangent_tolerance`` bounds the Euclidean norm of
    that projection, in information-standardised units. A poorly optimised
    null is rejected instead of silently treated as a valid score test.
    The caller must separately verify null feasibility: U, I and H alone do
    not contain the constraint values.
    """
    score = _vector(score, "score")
    matrix, factor = _spd_factor(information, "information")
    if matrix.shape[0] != score.size:
        raise ValueError("score and information dimensions differ")
    jacobian = _constraints(constraint_jacobian, score.size)
    if not np.isfinite(tangent_tolerance) or tangent_tolerance < 0:
        raise ValueError("tangent_tolerance must be finite and nonnegative")

    # I = L L'. Whitened normal rows are H L^{-T}; QR avoids squaring
    # their condition number when checking tangent stationarity.
    lower = np.tril(factor[0])
    whitened_score = solve_triangular(lower, score, lower=True, check_finite=False)
    normals = solve_triangular(lower, jacobian.T, lower=True, check_finite=False)
    normal_basis, _ = np.linalg.qr(normals, mode="reduced")
    tangent_score = whitened_score - normal_basis @ (normal_basis.T @ whitened_score)
    tangent_norm = float(np.linalg.norm(tangent_score))
    if tangent_norm > tangent_tolerance:
        raise ValueError(
            "null fit is not stationary in its tangent space: "
            f"standardised score norm {tangent_norm:.6g} exceeds {tangent_tolerance:.6g}"
        )

    inverse_score = cho_solve(factor, score, check_finite=False)
    inverse_normals = cho_solve(factor, jacobian.T, check_finite=False)
    return _quadratic_result(jacobian @ inverse_score, jacobian @ inverse_normals)


def fixed_coordinate_score_test(score, information, test_indices, *, tangent_tolerance=1e-5):
    """Score test when selected coordinates are fixed and all others are nuisance."""
    score = _vector(score, "score")
    indices = np.asarray(test_indices)
    if indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu":
        raise ValueError("test_indices must be a nonempty integer vector")
    if np.any(indices < 0) or np.any(indices >= score.size):
        raise ValueError("test_indices are out of bounds")
    if np.unique(indices).size != indices.size:
        raise ValueError("test_indices must not contain duplicates")
    return score_test(
        score, information, np.eye(score.size)[indices],
        tangent_tolerance=tangent_tolerance,
    )


def delta_wald_test(constraint_value, covariance, constraint_jacobian):
    """Wald test of g(theta)=0, with g and its Jacobian evaluated at the full fit."""
    value = _vector(constraint_value, "constraint_value")
    covariance, _ = _spd_factor(covariance, "covariance")
    jacobian = _constraints(constraint_jacobian, covariance.shape[0])
    if value.size != jacobian.shape[0]:
        raise ValueError("constraint values and Jacobian dimensions differ")
    return _quadratic_result(value, jacobian @ covariance @ jacobian.T)


def wald_test(estimate, covariance, constraint_jacobian, target=None):
    """Wald test of H theta = target (zero by default)."""
    estimate = _vector(estimate, "estimate")
    jacobian = _constraints(constraint_jacobian, estimate.size)
    target = np.zeros(jacobian.shape[0]) if target is None else _vector(target, "target")
    if target.size != jacobian.shape[0]:
        raise ValueError("target and constraint dimensions differ")
    return delta_wald_test(jacobian @ estimate - target, covariance, jacobian)


def likelihood_ratio_test(log_likelihood_full, log_likelihood_null, df, *, tolerance=1e-8):
    """Regular nested-model LRT; reject materially negative likelihood ordering.

    ``tolerance`` is an absolute log-likelihood difference allowed solely for
    roundoff. A negative difference within that tolerance gives statistic zero.
    """
    values = np.asarray([log_likelihood_full, log_likelihood_null, tolerance], dtype=float)
    if not np.all(np.isfinite(values)) or tolerance < 0:
        raise ValueError("log likelihoods and nonnegative tolerance must be finite")
    if isinstance(df, (bool, np.bool_)) or not isinstance(df, (int, np.integer)) or df < 1:
        raise ValueError("df must be a positive integer")
    difference = float(log_likelihood_full - log_likelihood_null)
    if difference < -tolerance:
        raise ValueError("full-model log likelihood is below the null-model log likelihood")
    stat = 2.0 * max(difference, 0.0)
    if not np.isfinite(stat):
        raise ValueError("likelihood-ratio statistic exceeds floating-point range")
    return TestResult(stat, int(df), float(chi2.sf(stat, df)))


def mixing_weight_covariance(pi, covariance, permutation=None):
    """Delta covariance for all weights, then optionally relabel components.

    ``covariance`` is the full theta covariance (or its eta marginal block),
    in the original fitted component ordering. ``permutation[new] = old``.
    In particular a change of ALR reference is handled by transforming to all
    weights *before* the permutation. The returned covariance is singular by
    design because weights sum to one.
    """
    pi = _vector(pi, "pi")
    if not pi.size or np.any(pi <= 0) or not np.isclose(pi.sum(), 1.0, rtol=0, atol=1e-10):
        raise ValueError("pi must be a strictly positive probability vector")
    dimension = pi.size - 1
    covariance = np.asarray(covariance, dtype=float)
    if dimension == 0 and covariance.shape == (0, 0):
        result = np.zeros((1, 1))
    else:
        covariance, _ = _spd_factor(covariance, "covariance")
        if covariance.shape[0] < dimension:
            raise ValueError("covariance is too small for the eta coordinates")
        jacobian = -pi[:, None] * pi[None, :-1]
        jacobian[:dimension, :] += np.diag(pi[:-1])
        result = jacobian @ covariance[:dimension, :dimension] @ jacobian.T
        result = (result + result.T) / 2.0
    if permutation is not None:
        permutation = np.asarray(permutation)
        if (permutation.shape != (pi.size,) or permutation.dtype.kind not in "iu"
                or not np.array_equal(np.sort(permutation), np.arange(pi.size))):
            raise ValueError("permutation must contain each component index exactly once")
        result = result[np.ix_(permutation, permutation)]
    return result


def _interval_inputs(estimate, standard_error, confidence_level):
    estimate, standard_error = np.broadcast_arrays(
        np.asarray(estimate, dtype=float), np.asarray(standard_error, dtype=float)
    )
    if not np.all(np.isfinite(estimate)) or not np.all(np.isfinite(standard_error)):
        raise ValueError("estimates and standard errors must be finite")
    if np.any(standard_error < 0):
        raise ValueError("standard errors must be nonnegative")
    if not np.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must lie strictly between zero and one")
    return estimate, standard_error, float(norm.ppf((1.0 + confidence_level) / 2.0))


def positive_wald_interval(estimate, standard_error, *, confidence_level=0.95):
    """Marginal delta interval on log scale, suitable for alpha or precision."""
    estimate, standard_error, z = _interval_inputs(estimate, standard_error, confidence_level)
    if np.any(estimate <= 0):
        raise ValueError("positive intervals require strictly positive estimates")
    half_width = z * standard_error / estimate
    with np.errstate(over="ignore", under="ignore"):
        lower = np.exp(np.log(estimate) - half_width)
        upper = np.exp(np.log(estimate) + half_width)
    if np.any(lower <= 0) or not np.all(np.isfinite(upper)):
        raise ValueError("log-scale interval exceeds floating-point range")
    return lower, upper


def probability_wald_interval(estimate, standard_error, *, confidence_level=0.95):
    """Marginal logit-delta interval for a pi or mu coordinate.

    Supply a marginal SE computed using the *full* covariance transformation.
    These separate marginal intervals are not a joint confidence region on a
    simplex and their endpoints need not sum to one.
    """
    estimate, standard_error, z = _interval_inputs(estimate, standard_error, confidence_level)
    if np.any(estimate <= 0) or np.any(estimate >= 1):
        raise ValueError("probability intervals require estimates strictly between zero and one")
    half_width = z * standard_error / (estimate * (1.0 - estimate))
    lower = expit(logit(estimate) - half_width)
    upper = expit(logit(estimate) + half_width)
    if np.any(lower <= 0) or np.any(upper >= 1):
        raise ValueError("logit-scale interval exceeds floating-point range")
    return lower, upper


def bic(log_likelihood, n_parameters, n_observations):
    """BIC on the smaller-is-better (-2 log likelihood) convention."""
    if not np.isfinite(log_likelihood):
        raise ValueError("log_likelihood must be finite")
    for name, value, minimum in (("n_parameters", n_parameters, 0), ("n_observations", n_observations, 1)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    value = float(-2.0 * log_likelihood + n_parameters * np.log(n_observations))
    if not np.isfinite(value):
        raise ValueError("BIC exceeds floating-point range")
    return value


def entropy_icl(log_likelihood, n_parameters, responsibilities):
    """Entropy approximation to ICL: BIC - 2 sum(r log r), smaller is better.

    This names the soft-entropy approximation explicitly; it is not an exact
    integrated complete-data likelihood. Zero responsibilities contribute zero.
    """
    responsibilities = np.asarray(responsibilities, dtype=float)
    if responsibilities.ndim != 2 or 0 in responsibilities.shape:
        raise ValueError("responsibilities must be a nonempty matrix")
    if not np.all(np.isfinite(responsibilities)) or np.any(responsibilities < 0):
        raise ValueError("responsibilities must be finite and nonnegative")
    if not np.allclose(responsibilities.sum(axis=1), 1.0, rtol=0, atol=1e-10):
        raise ValueError("responsibility rows must sum to one")
    penalty = -2.0 * float(np.sum(xlogy(responsibilities, responsibilities)))
    return bic(log_likelihood, n_parameters, responsibilities.shape[0]) + penalty
