"""Exact K=2 Louis operations without a q-by-q allocation.

Inference coordinates are (log(pi1/pi2), alpha1, alpha2), with raw shapes.
The complete information C is block diagonal (diagonal-minus-rank-one
Dirichlet blocks); the missing information is B B.T with N columns.
No ridge, pseudoinverse, variance clipping or eigenvalue repair is used.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import dpocon
from scipy.special import digamma, gammaln, logsumexp, polygamma


def validate(X, pi, alpha):
    X, pi, alpha = (np.asarray(v, dtype=float) for v in (X, pi, alpha))
    if X.ndim != 2 or min(X.shape) < 2 or X.shape[0] > 10000 or X.shape[1] > 15000:
        raise ValueError("Expected 2<=N<=10000 and 2<=p<=15000")
    if pi.shape != (2,) or alpha.shape != (2, X.shape[1]):
        raise ValueError("Structured engine supports K=2 only")
    if any(not np.all(np.isfinite(v)) or np.any(v <= 0) for v in (X, pi, alpha)):
        raise ValueError("Data, shapes and weights must be finite and strictly positive")
    if not np.isclose(pi.sum(), 1., atol=1e-12, rtol=0) or not np.allclose(X.sum(1), 1., atol=1e-10, rtol=0):
        raise ValueError("Weights and composition rows must sum to one")
    return X, pi, alpha


def terms_from_logx(logx, pi, alpha):
    weighted = logx @ (alpha - 1.).T + gammaln(alpha.sum(1)) - gammaln(alpha).sum(1) + np.log(pi)
    normaliser = logsumexp(weighted, axis=1)
    gamma = np.exp(weighted - normaliser[:, None])
    A = tuple(logx + digamma(a.sum()) - digamma(a) for a in alpha)
    score = np.concatenate(([gamma[:, 0].sum() - len(logx)*pi[0]],
                            (gamma[:, 0, None]*A[0]).sum(0),
                            (gamma[:, 1, None]*A[1]).sum(0)))
    return float(normaliser.sum()), gamma, A, score


class CompleteBlock:
    """Positive diagonal minus c*11.T, represented in linear space."""
    def __init__(self, diagonal, c=0.):
        self.diagonal = np.asarray(diagonal, dtype=float)
        self.c = float(c)
        self.inverse_diagonal = 1./self.diagonal
        self.denominator = 1. - self.c*self.inverse_diagonal.sum()
        if (not np.all(np.isfinite(self.diagonal)) or np.any(self.diagonal <= 0)
                or not np.isfinite(self.denominator) or self.denominator <= 0):
            raise ValueError("Complete-information block is not positive definite")

    def apply(self, value):
        value = np.asarray(value, dtype=float)
        return self.diagonal[:, None]*value - self.c*value.sum(0)[None, :]

    def solve(self, value):
        value = np.asarray(value, dtype=float)
        scaled = self.inverse_diagonal[:, None]*value
        return scaled + (self.c/self.denominator)*self.inverse_diagonal[:, None]*scaled.sum(0)[None, :]


class StructuredInformation:
    """Observed information for all or selected complete-information blocks.

    active_components=() evaluates mixing-weight information only; excluding
    a fixed component gives the exact null-tangent information. The full raw
    score is always retained, while score uses the selected coordinate rows.
    """
    def __init__(self, X, pi, alpha, *, active_components=(0, 1)):
        X, pi, alpha = validate(X, pi, alpha)
        if tuple(active_components) not in ((), (0,), (1,), (0, 1)):
            raise ValueError("Invalid active component subset")
        self.n, self.p = X.shape
        self.pi, self.alpha = pi.copy(), alpha.copy()
        self.active_components = tuple(active_components)
        self.log_likelihood, self.gamma, A, self.full_score = terms_from_logx(np.log(X), pi, alpha)
        root = np.sqrt(self.gamma[:, 0]*self.gamma[:, 1])
        blocks = [CompleteBlock([self.n*pi[0]*pi[1]])]
        B = [root[None, :]]
        rows = [0]
        for k in self.active_components:
            nk = self.gamma[:, k].sum()
            blocks.append(CompleteBlock(nk*polygamma(1, alpha[k]), nk*polygamma(1, alpha[k].sum())))
            B.append((A[k]*((1 if k == 0 else -1)*root[:, None])).T)
            rows.extend(range(1+k*self.p, 1+(k+1)*self.p))
        self.blocks = blocks
        self.rows = np.asarray(rows, dtype=int)
        self.score = self.full_score[self.rows]
        self.B = np.concatenate(B)
        self.q = len(self.rows)
        self.CinvB = self._complete(self.B, solve=True)
        small = np.eye(self.n) - self.B.T@self.CinvB
        self.small = .5*(small+small.T)
        try:
            self.factor = cho_factor(self.small, lower=True, check_finite=True)
            self.reciprocal_condition, condition_status = dpocon(self.factor[0], float(np.linalg.norm(self.small, 1)), uplo="L")
            if condition_status != 0 or self.reciprocal_condition < 1e-12:
                raise ValueError("Structured information is numerically singular (rcond < 1e-12)")
        except (np.linalg.LinAlgError, ValueError) as exc:
            raise ValueError("Observed information is not positive definite (structured check)") from exc

    def _complete(self, value, *, solve=False):
        value = np.asarray(value, dtype=float)
        was_vector = value.ndim == 1
        if was_vector:
            value = value[:, None]
        if value.ndim != 2 or value.shape[0] != self.q:
            raise ValueError("Information operand shape mismatch")
        result = np.empty_like(value)
        start = 0
        for block in self.blocks:
            end = start+len(block.diagonal)
            result[start:end] = (block.solve if solve else block.apply)(value[start:end])
            start = end
        return result[:, 0] if was_vector else result

    def apply(self, value):
        value = np.asarray(value, dtype=float)
        return self._complete(value) - self.B@(self.B.T@value)

    def solve(self, value):
        first = self._complete(value, solve=True)
        return first+self.CinvB@cho_solve(self.factor, self.B.T@first, check_finite=True)

    def quadratic_score(self):
        result = float(self.score@self.solve(self.score))
        if not np.isfinite(result) or result < 0:
            raise ValueError("Invalid information-standardised score norm")
        return result

    def covariance_for_jacobian(self, J):
        J = np.asarray(J, dtype=float)
        if J.ndim != 2 or J.shape[1] != self.q or not np.all(np.isfinite(J)):
            raise ValueError("Jacobian must be a finite matrix with q columns")
        result = J@self.solve(J.T)
        result = .5*(result+result.T)
        if not np.all(np.isfinite(result)) or np.any(np.diag(result) <= 0):
            raise ValueError("Invalid delta covariance")
        return result

    def component_wald(self, component, difference):
        """Exact inverse marginal covariance for all shapes in one component."""
        if self.active_components != (0, 1) or component not in (0, 1):
            raise ValueError("Global Wald requires full information and component 0 or 1")
        d = np.asarray(difference, dtype=float)
        if d.shape != (self.p,):
            raise ValueError("Wald difference has wrong dimension")
        start = 1+component*self.p
        Ba = self.B[start:start+self.p]
        block = self.blocks[1+component]
        # The nuisance-only Schur problem uses I - B_b.T C_b^-1 B_b.
        nuisance_small = self.small+Ba.T@block.solve(Ba)
        nuisance_small = .5*(nuisance_small+nuisance_small.T)
        try:
            factor = cho_factor(nuisance_small, lower=True, check_finite=True)
        except (np.linalg.LinAlgError, ValueError) as exc:
            raise ValueError("Nuisance information is not positive definite") from exc
        projected = Ba.T@d
        result = float(d@block.apply(d[:, None])[:, 0] - projected@cho_solve(factor, projected))
        if not np.isfinite(result) or result < 0:
            raise ValueError("Invalid global Wald statistic")
        return result
