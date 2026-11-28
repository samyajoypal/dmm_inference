"""Exact bounded general-K Louis operators for the revision application runner.

Coordinates are ``(eta[0:K-1], alpha.ravel())`` with the last weight as ALR
reference and *raw* Dirichlet shapes. Complete information is block diagonal;
missing information has at most N(K-1) columns. No q-by-q array, ridge,
pseudoinverse, covariance clipping or eigenvalue repair is used.

An optional full-row-rank linear ``constraint_jacobian`` supplies a tangent
space. In that case ``solve`` returns the covariance operator on that tangent,
``quadratic_score`` measures tangent stationarity, and ``apply`` still applies
the ambient observed information. Positive definiteness is then asserted only
on the stated tangent, not throughout the unrestricted parameter space.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.linalg.lapack import dpocon
from scipy.special import digamma, gammaln, polygamma

from .highdim_information import CompleteBlock


MAX_OBSERVATIONS = 1000
MAX_PARTS = 20000
MAX_COMPONENTS = 6
MAX_CONSTRAINTS = 32
DEFAULT_MAX_WORKING_BYTES = 10 * 1024**3
MIN_RECIPROCAL_CONDITION = 1e-12


def _positive_integer(value, name, upper):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if not 1 <= value <= upper:
        raise ValueError(f"{name} must be in 1..{upper}")
    return int(value)


def estimate_working_bytes(n, p, K, constraint_count=0):
    """Conservative ndarray working-set estimate; this allocates no data arrays.

    Includes input/log-data, all component scores, four q-by-r allowances,
    five r-by-r allowances, constraints and small work arrays, with r=N(K-1).
    Python/library overhead and unrelated caller-held arrays are outside this
    estimate; callers must leave headroom inside the scheduler allocation.
    """
    n = _positive_integer(n, "N", MAX_OBSERVATIONS)
    p = _positive_integer(p, "p", MAX_PARTS)
    K = _positive_integer(K, "K", MAX_COMPONENTS)
    if p < 2:
        raise ValueError("p must be at least 2")
    if (isinstance(constraint_count, (bool, np.bool_))
            or not isinstance(constraint_count, (int, np.integer))
            or not 0 <= constraint_count <= MAX_CONSTRAINTS):
        raise ValueError(f"constraint_count must be in 0..{MAX_CONSTRAINTS}")
    q, r = K - 1 + K*p, n*(K-1)
    if constraint_count >= q:
        raise ValueError("Constraints must leave a nonempty tangent space")
    elements = ((K+3)*n*p + 4*q*r + 5*r*r + 4*q*constraint_count
                + 4*n*K*K + 20*q + 64*q)
    return {"N": n, "p": p, "K": K, "q": q,
            "missing_rank_bound": r, "constraint_count": int(constraint_count),
            "total_bytes": int(8*elements),
            "scope": "Conservative information-operator ndarray working set; excludes process/library overhead and unrelated caller arrays."}


def check_shape(shape, K, *, max_working_bytes=DEFAULT_MAX_WORKING_BYTES,
                constraint_count=0):
    """Validate dimensions and memory budget before information allocations."""
    if len(shape) != 2:
        raise ValueError("Expected a two-dimensional data matrix")
    estimate = estimate_working_bytes(shape[0], shape[1], K, constraint_count)
    if (isinstance(max_working_bytes, (bool, np.bool_))
            or not isinstance(max_working_bytes, (int, np.integer))
            or max_working_bytes < 1):
        raise ValueError("max_working_bytes must be a positive integer")
    if estimate["total_bytes"] > max_working_bytes:
        raise MemoryError(f"Information working-set estimate {estimate['total_bytes']} exceeds budget {max_working_bytes}")
    return estimate


def validate(X, pi, alpha, *, max_working_bytes=DEFAULT_MAX_WORKING_BYTES,
             constraint_count=0):
    """Reject invalid inputs; never close data, replace zeros, or normalize pi."""
    X, pi, alpha = (np.asarray(v, dtype=float) for v in (X, pi, alpha))
    if pi.ndim != 1:
        raise ValueError("pi must have shape (K,)")
    check_shape(X.shape, pi.size, max_working_bytes=max_working_bytes,
                constraint_count=constraint_count)
    if alpha.shape != (pi.size, X.shape[1]):
        raise ValueError("alpha must have shape (K,p)")
    if any(not np.all(np.isfinite(v)) or np.any(v <= 0) for v in (X, pi, alpha)):
        raise ValueError("Data, weights and shapes must be finite and strictly positive")
    if not np.isclose(pi.sum(), 1., rtol=0, atol=1e-12):
        raise ValueError("Weights must sum to one")
    if not np.allclose(X.sum(axis=1), 1., rtol=0, atol=1e-10):
        raise ValueError("Composition rows must sum to one")
    return X, pi, alpha


def terms_from_logx(logx, pi, alpha):
    """Return log likelihood, posterior weights, shape-score blocks and score.

    No information operator is allocated. The fitting caller validates the
    fixed data once; finite output checks protect subsequent optimizer calls.
    A shifted normalization computes posterior weights without subtracting two
    large log-density totals. This is algebraically the same mixture likelihood.
    """
    logx, pi, alpha = (np.asarray(v, dtype=float) for v in (logx, pi, alpha))
    if logx.ndim != 2 or pi.ndim != 1 or alpha.shape != (len(pi), logx.shape[1]):
        raise ValueError("Incompatible log-data/parameter dimensions")
    estimate_working_bytes(logx.shape[0], logx.shape[1], len(pi))
    if (not np.all(np.isfinite(pi)) or np.any(pi <= 0)
            or not np.isclose(pi.sum(), 1., rtol=0, atol=1e-12)
            or not np.all(np.isfinite(alpha)) or np.any(alpha <= 0)):
        raise ValueError("Invalid mixture parameters")
    weighted = logx @ (alpha-1.).T + gammaln(alpha.sum(1)) - gammaln(alpha).sum(1) + np.log(pi)
    maximum = weighted.max(axis=1, keepdims=True)
    shifted = np.exp(weighted-maximum)
    sums = shifted.sum(axis=1, keepdims=True)
    gamma = shifted/sums
    normaliser = maximum[:, 0]+np.log(sums[:, 0])
    A = tuple(logx + digamma(a.sum()) - digamma(a) for a in alpha)
    score = np.concatenate((gamma[:, :-1].sum(axis=0)-len(logx)*pi[:-1],
                            *[(gamma[:, k, None]*A[k]).sum(axis=0) for k in range(len(pi))]))
    if not np.all(np.isfinite(normaliser)) or not np.all(np.isfinite(score)):
        raise ValueError("Nonfinite likelihood or score")
    return float(normaliser.sum()), gamma, A, score


def _categorical_factor(gamma):
    """Stable exact categorical covariance factors, without spectral clipping.

    diag(sqrt(gamma)) Q factors diag(gamma)-gamma gamma', where columns of Q
    span the orthogonal complement of sqrt(gamma). A Householder reflection
    with the least-probable category as pivot avoids cancellation. Exactly zero
    columns are removed; no thresholding of small probabilities is performed.
    """
    n, K = gamma.shape
    if K == 1:
        return np.empty((1, 0)), np.empty(0, dtype=int)
    factors = np.empty((n, K, K-1))
    for i, probabilities in enumerate(gamma):
        root = np.sqrt(probabilities)
        pivot = int(np.argmin(root))
        columns = np.delete(np.arange(K), pivot)
        u = -root.copy(); u[pivot] += 1.
        Q = np.eye(K)[:, columns]-np.outer(u, u[columns])/(1.-root[pivot])
        factors[i] = root[:, None]*Q
    flat = factors.transpose(1, 0, 2).reshape(K, n*(K-1))
    observations = np.repeat(np.arange(n), K-1)
    keep = np.any(flat != 0., axis=0)
    return flat[:, keep], observations[keep]


class _WeightBlock:
    def __init__(self, n, pi):
        weights = pi[:-1]
        self.matrix = n*(np.diag(weights)-np.outer(weights, weights))
        self.dimension = len(weights)
        try:
            self.factor = cho_factor(self.matrix, lower=True, check_finite=True)
        except (np.linalg.LinAlgError, ValueError) as exc:
            raise ValueError("Complete weight information is not positive definite") from exc

    def apply(self, value):
        return self.matrix@value

    def solve(self, value):
        return cho_solve(self.factor, value, check_finite=True)


class RealDataInformation:
    """Louis information/covariance actions on full or constrained space.

    ``reciprocal_condition`` describes the low-rank correction system, not the
    full information matrix in its differently scaled raw coordinates.
    """
    def __init__(self, X, pi, alpha, *, max_working_bytes=DEFAULT_MAX_WORKING_BYTES,
                 constraint_jacobian=None):
        constraint = None if constraint_jacobian is None else np.asarray(constraint_jacobian, dtype=float)
        if constraint is not None and constraint.ndim != 2:
            raise ValueError("constraint_jacobian must be a matrix")
        d = 0 if constraint is None else constraint.shape[0]
        X, pi, alpha = validate(X, pi, alpha, max_working_bytes=max_working_bytes,
                                constraint_count=d)
        self.n, self.p = X.shape
        self.K, self.q = len(pi), len(pi)-1+len(pi)*self.p
        self.resource_estimate = check_shape(X.shape, self.K, max_working_bytes=max_working_bytes,
                                             constraint_count=d)
        if constraint is not None and (constraint.shape[1] != self.q or not np.all(np.isfinite(constraint))):
            raise ValueError("Constraint Jacobian must be finite with q columns")
        self.constraint_jacobian = np.empty((0, self.q)) if constraint is None else constraint.copy()
        self.tangent_dimension = self.q-d
        self.pi, self.alpha = pi.copy(), alpha.copy()
        self.log_likelihood, self.gamma, A, self.score = terms_from_logx(np.log(X), pi, alpha)
        self.full_score = self.score
        self.blocks = []
        if self.K > 1:
            self.blocks.append((_WeightBlock(self.n, pi), self.K-1))
        for k in range(self.K):
            nk = float(self.gamma[:, k].sum())
            block = CompleteBlock(nk*polygamma(1, alpha[k]), nk*polygamma(1, alpha[k].sum()))
            self.blocks.append((block, self.p))
        self._constraint_factor = None
        self._CinvJ = np.empty((self.q, 0))
        if d:
            self._CinvJ = self._complete(self.constraint_jacobian.T, solve=True)
            gram = self.constraint_jacobian@self._CinvJ
            gram = .5*(gram+gram.T)
            try:
                self._constraint_factor = cho_factor(gram, lower=True, check_finite=True)
                condition, status = dpocon(self._constraint_factor[0], float(np.linalg.norm(gram, 1)), uplo="L")
                if status or condition < MIN_RECIPROCAL_CONDITION:
                    raise ValueError("Dependent or numerically singular constraints")
            except (np.linalg.LinAlgError, ValueError) as exc:
                raise ValueError("Constraint Jacobian is not numerically full row rank") from exc
        categorical, observations = _categorical_factor(self.gamma)
        self.missing_columns = categorical.shape[1]
        self.B = np.empty((self.q, self.missing_columns))
        self.B[:self.K-1] = categorical[:-1]
        offset = self.K-1
        for k in range(self.K):
            self.B[offset:offset+self.p] = A[k][observations].T*categorical[k]
            offset += self.p
        self.CinvB = self._tangent_complete_inverse(self.B)
        self.small = np.eye(self.missing_columns)-self.B.T@self.CinvB
        self.small = .5*(self.small+self.small.T)
        self.factor = None
        self.reciprocal_condition = 1.
        if self.missing_columns:
            try:
                self.factor = cho_factor(self.small, lower=True, check_finite=True)
                self.reciprocal_condition, status = dpocon(self.factor[0], float(np.linalg.norm(self.small, 1)), uplo="L")
                if status or self.reciprocal_condition < MIN_RECIPROCAL_CONDITION:
                    raise ValueError("Information is numerically singular")
            except (np.linalg.LinAlgError, ValueError) as exc:
                scope = "constraint tangent" if d else "full parameter space"
                raise ValueError(f"Observed information is not positive definite on {scope}") from exc

    def _complete(self, value, *, solve=False):
        value = np.asarray(value, dtype=float)
        vector = value.ndim == 1
        if vector:
            value = value[:, None]
        if value.ndim != 2 or value.shape[0] != self.q:
            raise ValueError("Information operand must have q rows")
        output = np.empty_like(value)
        offset = 0
        for block, dimension in self.blocks:
            target = slice(offset, offset+dimension)
            output[target] = (block.solve if solve else block.apply)(value[target])
            offset += dimension
        return output[:, 0] if vector else output

    def _tangent_complete_inverse(self, value):
        result = self._complete(value, solve=True)
        if self._constraint_factor is not None:
            coefficients = cho_solve(self._constraint_factor, self.constraint_jacobian@result, check_finite=True)
            # Small row chunks prevent an extra q-by-r projection allocation.
            for start in range(0, self.q, 512):
                result[start:start+512] -= self._CinvJ[start:start+512]@coefficients
        return result

    def _operand(self, value):
        value = np.asarray(value, dtype=float)
        if value.ndim not in (1, 2) or value.shape[0] != self.q or not np.all(np.isfinite(value)):
            raise ValueError("Information operand must be finite with q rows")
        if value.ndim == 2 and value.shape[1] > (256 if self.q <= 256 else 64):
            raise ValueError("Too many simultaneous right-hand sides; use bounded target batches")
        return value

    def apply(self, value):
        """Apply ambient observed information, including for constrained objects."""
        value = self._operand(value)
        return self._complete(value)-self.B@(self.B.T@value)

    def solve(self, value):
        """Apply full covariance, or constrained-tangent covariance if specified."""
        value = self._operand(value)
        first = self._tangent_complete_inverse(value)
        if self.factor is not None:
            first += self.CinvB@cho_solve(self.factor, self.B.T@first, check_finite=True)
        if not np.all(np.isfinite(first)):
            raise ValueError("Nonfinite covariance action")
        return first

    def quadratic_score(self):
        # Form the projected covector first. This evaluates the same U' V U
        # as solve(), but as sums of squares; it avoids subtractive cancellation
        # when a restricted score lies almost wholly normal to the tangent.
        covector = self.score.copy()
        if self._constraint_factor is not None:
            multipliers = cho_solve(
                self._constraint_factor,
                self.constraint_jacobian@self._complete(covector, solve=True),
                check_finite=True,
            )
            covector -= self.constraint_jacobian.T@multipliers
        value, offset = 0., 0
        for block, dimension in self.blocks:
            part = covector[offset:offset+dimension]
            if isinstance(block, _WeightBlock):
                whitened = solve_triangular(block.factor[0], part, lower=True,
                                            check_finite=True)
                value += float(whitened@whitened)
            else:
                value += float(np.dot(part*part, block.inverse_diagonal)
                               + (block.c/block.denominator)
                               * np.dot(block.inverse_diagonal, part)**2)
            offset += dimension
        if self.factor is not None:
            right = self.B.T@self._complete(covector, solve=True)
            whitened = solve_triangular(self.factor[0], right, lower=True,
                                        check_finite=True)
            value += float(whitened@whitened)
        if not np.isfinite(value) or value < 0:
            raise ValueError("Invalid information-standardized score norm")
        return float(value)

    def covariance_for_jacobian(self, J):
        J = np.asarray(J, dtype=float)
        if J.ndim != 2 or J.shape[1] != self.q or not np.all(np.isfinite(J)):
            raise ValueError("Target Jacobian must be finite with q columns")
        value = J@self.solve(J.T)
        value = .5*(value+value.T)
        if not np.all(np.isfinite(value)) or np.any(np.diag(value) <= 0):
            raise ValueError("Invalid or constant target covariance")
        return value
