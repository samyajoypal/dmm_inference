"""Constrained, low-dimensional reference fits for revision validation.

This is a separate direct-likelihood optimiser, not a replacement for the
historical mean/precision EM pipeline. Its finite multistart search supplies
local optima only. Component slots retain their labels throughout each fit.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import logsumexp

from .likelihood import evaluate, theta_from_parameters, validate_data, validate_parameters
from .hypotheses import linear_constraint


HYPOTHESES = ("unrestricted", "T1", "T2", "T3", "T4")


@dataclass(frozen=True)
class ReferenceFit:
    pi: np.ndarray
    alpha: np.ndarray
    log_likelihood: float
    score: np.ndarray
    information: np.ndarray
    responsibilities: np.ndarray
    success: bool
    gradient_norm: float | None
    constraint_residual: float
    n_iter: int
    start_records: list
    hypothesis: str
    component: int
    transformed_gradient_norm: float
    boundary_hit: bool
    message: str
    diagnostic_reason: str
    label_permutation: tuple

    @property
    def theta(self):
        return theta_from_parameters(self.pi, self.alpha)


def constraint_jacobian(K, p, hypothesis, component=0):
    """Jacobian of raw-coordinate equality constraints; rows are independent."""
    if (isinstance(K, (bool, np.bool_)) or isinstance(p, (bool, np.bool_))
            or not isinstance(K, (int, np.integer)) or not isinstance(p, (int, np.integer))
            or K < 1 or p < 2):
        raise ValueError("K and p must be integers with K >= 1 and p >= 2")
    _validate_hypothesis(K, hypothesis, component)
    q = K - 1 + K * p
    if hypothesis == "unrestricted":
        return np.zeros((0, q))
    return linear_constraint(K, p, hypothesis, component).matrix


def _validate_hypothesis(K, hypothesis, component):
    if hypothesis not in HYPOTHESES:
        raise ValueError(f"hypothesis must be one of {HYPOTHESES}")
    if hypothesis != "unrestricted" and K < 2:
        raise ValueError("Constrained T1--T4 fits require K >= 2")
    if isinstance(component, (bool, np.bool_)) or not isinstance(component, (int, np.integer)) or not 0 <= component < K:
        raise ValueError("component must be a valid integer component slot")


def _softmax_reference(eta):
    logits = np.r_[eta, 0.0]
    return np.exp(logits - logsumexp(logits))


class _Parameterisation:
    """Exact map to a constrained interior, with its raw-coordinate Jacobian."""

    def __init__(self, K, p, hypothesis, component):
        self.K, self.p, self.hypothesis, self.component = K, p, hypothesis, component
        self.n_eta = 0 if hypothesis == "T2" else K - 1
        if hypothesis == "T1":
            self.dimension = self.n_eta + K * (p - 1) + 1
            self.bounds = [(-20.0, 20.0)] * (self.dimension - 1) + [(-12.0, 12.0)]
        else:
            removed = p - 1 if hypothesis == "T3" else p if hypothesis == "T4" else 0
            self.dimension = self.n_eta + K * p - removed
            self.bounds = [(-20.0, 20.0)] * self.n_eta + [(-12.0, 12.0)] * (self.dimension - self.n_eta)

    def encode(self, pi, alpha):
        eta = np.log(pi[:-1] / pi[-1]) if self.n_eta else np.empty(0)
        if self.hypothesis == "T1":
            means = alpha / alpha.sum(axis=1)[:, None]
            mean_eta = np.log(means[:, :-1] / means[:, -1, None]).ravel()
            return np.r_[eta, mean_eta, np.log(np.average(alpha.sum(axis=1), weights=pi))]
        values = []
        for j in range(self.K):
            if j == self.component and self.hypothesis == "T4":
                continue
            if j == self.component and self.hypothesis == "T3":
                values.append(np.log(alpha[j].mean()))
            else:
                values.extend(np.log(alpha[j]))
        return np.r_[eta, values]

    def decode(self, z):
        K, p, offset = self.K, self.p, self.K - 1
        pi = _softmax_reference(z[: self.n_eta]) if self.hypothesis != "T2" else np.full(K, 1 / K)
        J = np.zeros((offset + K * p, self.dimension))
        if self.n_eta:
            J[:offset, :offset] = np.eye(offset)
        alpha = np.empty((K, p))
        pos = self.n_eta
        if self.hypothesis == "T1":
            tau = np.exp(z[-1])
            for j in range(K):
                mu = _softmax_reference(z[pos : pos + p - 1])
                alpha[j] = tau * mu
                rows = slice(offset + j * p, offset + (j + 1) * p)
                J[rows, pos : pos + p - 1] = tau * (np.diag(mu) - np.outer(mu, mu))[:, : p - 1]
                J[rows, -1] = alpha[j]
                pos += p - 1
        else:
            for j in range(K):
                rows = slice(offset + j * p, offset + (j + 1) * p)
                if j == self.component and self.hypothesis == "T4":
                    alpha[j] = 1.0
                elif j == self.component and self.hypothesis == "T3":
                    alpha[j] = np.exp(z[pos])
                    J[rows, pos] = alpha[j]
                    pos += 1
                else:
                    alpha[j] = np.exp(z[pos : pos + p])
                    J[rows, pos : pos + p] = np.diag(alpha[j])
                    pos += p
        return pi, alpha, J


def _random_initial(X, K, rng):
    """Seeded Lloyd starts in centred log ratios, followed by moment estimates.

    Small seeded log-scale perturbations make the initial parameter vectors
    different even when Lloyd clustering finds the same partition. Start
    labels are ordered once by descending weight, with mean composition as a
    deterministic tie breaker. No relabelling occurs during optimisation.
    """
    n, p = X.shape
    Y = np.log(X)
    Y = Y - Y.mean(axis=1, keepdims=True)
    centres = [Y[int(rng.integers(n))]]
    for _ in range(1, K):
        distance = np.min(np.sum((Y[:, None, :] - np.array(centres)[None, :, :]) ** 2, axis=2), axis=1)
        idx = int(rng.choice(n, p=distance / distance.sum())) if distance.sum() > 0 else int(rng.integers(n))
        centres.append(Y[idx])
    centres = np.array(centres)
    for _ in range(25):
        labels = np.argmin(np.sum((Y[:, None, :] - centres[None, :, :]) ** 2, axis=2), axis=1)
        updated = np.array([Y[labels == j].mean(axis=0) if np.any(labels == j) else Y[int(rng.integers(n))] for j in range(K)])
        if np.allclose(updated, centres, atol=1e-10, rtol=0):
            break
        centres = updated
    counts = np.bincount(labels, minlength=K)
    pi = (counts + 0.5) / (n + 0.5 * K)
    alpha = np.empty((K, p))
    for j in range(K):
        group = X[labels == j] if counts[j] >= 2 else X
        mean = group.mean(axis=0)
        variance = group.var(axis=0)
        estimates = mean * (1 - mean) / np.maximum(variance, 1e-12) - 1
        tau = np.median(estimates[estimates > 0]) if np.any(estimates > 0) else float(p)
        tau = np.clip(tau, 0.2, 500.0)
        alpha[j] = np.maximum(mean * tau, 0.02)
    alpha *= np.exp(rng.normal(0.0, 0.15, size=alpha.shape))
    logpi = np.log(pi) + rng.normal(0.0, 0.10, size=K)
    pi = np.exp(logpi - logsumexp(logpi))
    order = sorted(range(K), key=lambda j: (-pi[j], *alpha[j] / alpha[j].sum()))
    return pi[order], alpha[order]


def _diagnostics(ev, J, z, mapping, gradient_tolerance):
    transformed = J.T @ ev.score
    tangent_information = J.T @ ev.information @ J
    try:
        factor = cho_factor(tangent_information, lower=True, check_finite=True)
        norm = float(np.sqrt(max(0.0, transformed @ cho_solve(factor, transformed))))
    except (np.linalg.LinAlgError, ValueError):
        norm = None
    if norm is not None and not np.isfinite(norm):
        norm = None
    boundary = any(value <= low + 1e-6 or value >= high - 1e-6 for value, (low, high) in zip(z, mapping.bounds))
    reason = ("tangent_information_not_positive_definite" if norm is None else
              "safeguard_boundary" if boundary else
              "tangent_score_exceeds_tolerance" if norm > gradient_tolerance else "ok")
    return norm, float(np.linalg.norm(transformed, ord=np.inf)), boundary, reason == "ok", reason


def fit_reference(X, K, *, hypothesis="unrestricted", component=0, initial=None,
                  seed=0, n_starts=5, max_iter=1000, gradient_tolerance=1e-5):
    """Fit a small DMM using exact constraints and independently seeded starts.

    ``n_starts`` is the total number of starts, including ``initial`` when
    supplied. Initial parameters are projected into the requested constraint
    through the exact map. Supplied labels are retained. For T3/T4, nonsupplied
    starts cycle the constrained slot across the K data-derived initial
    clusters, rather than always constraining the largest initial cluster.
    These permutations happen only before optimisation and are recorded as
    ``initial_permutation[new_slot] = original_initial_cluster``. Covering all
    assignments requires at least K nonsupplied starts. ``gradient_norm`` is
    the information-whitened null-tangent score norm, not the unscaled full
    score (which is generally nonzero at a constrained optimum).

    Optimisation bounds are numerical safeguards: ALR coordinates in [-20,20]
    and log shape/precision in [-12,12]. A solution on a safeguard bound is
    reported as unsuccessful. No claim of a global MLE is made.
    """
    X = validate_data(X, K)
    _validate_hypothesis(K, hypothesis, component)
    if K > len(X):
        raise ValueError("K must not exceed the number of observations")
    if not isinstance(n_starts, (int, np.integer)) or isinstance(n_starts, (bool, np.bool_)) or not 1 <= n_starts <= 20:
        raise ValueError("n_starts must be an integer between 1 and 20")
    if not isinstance(max_iter, (int, np.integer)) or not 1 <= max_iter <= 5000:
        raise ValueError("max_iter must be an integer between 1 and 5000")
    if not np.isfinite(gradient_tolerance) or gradient_tolerance <= 0:
        raise ValueError("gradient_tolerance must be positive and finite")
    if initial is not None:
        initial = validate_parameters(*initial)
        if initial[1].shape != (K, X.shape[1]):
            raise ValueError("Initial parameters have incompatible dimensions")
    mapping = _Parameterisation(K, X.shape[1], hypothesis, component)
    rng = np.random.default_rng(seed)
    records, candidates = [], []
    for start_index in range(n_starts):
        start_seed = int(rng.integers(0, 2**32 - 1))
        supplied = initial is not None and start_index == 0
        pi0, alpha0 = initial if supplied else _random_initial(X, K, np.random.default_rng(start_seed))
        initial_permutation = np.arange(K)
        if not supplied and hypothesis in ("T3", "T4"):
            # The starting clusters have a deterministic weight order. Explore
            # which one carries the restriction without using generating truth.
            nonsupplied_index = start_index - int(initial is not None)
            source_cluster = nonsupplied_index % K
            initial_permutation[component], initial_permutation[source_cluster] = (
                initial_permutation[source_cluster], initial_permutation[component]
            )
            pi0, alpha0 = pi0[initial_permutation], alpha0[initial_permutation]
        z0 = mapping.encode(pi0, alpha0)
        if any(not low <= value <= high for value, (low, high) in zip(z0, mapping.bounds)):
            raise ValueError("Initial parameters lie outside reference optimisation safeguards")

        def objective(z):
            pi, alpha, J = mapping.decode(z)
            ev = evaluate(X, pi, alpha, with_information=False)
            return -ev.log_likelihood / len(X), -(J.T @ ev.score) / len(X)

        result = minimize(objective, z0, jac=True, method="L-BFGS-B", bounds=mapping.bounds,
                          options={"maxiter": max_iter, "ftol": 1e-15, "gtol": 1e-11, "maxls": 50, "maxcor": 30})
        pi, alpha, J = mapping.decode(result.x)
        ev = evaluate(X, pi, alpha)
        norm, transformed_norm, boundary, stationary, reason = _diagnostics(ev, J, result.x, mapping, gradient_tolerance)
        H = constraint_jacobian(K, X.shape[1], hypothesis, component)
        target = np.ones(X.shape[1]) if hypothesis == "T4" else np.zeros(len(H))
        residual = float(np.max(np.abs(H @ theta_from_parameters(pi, alpha) - target))) if len(H) else 0.0
        success = bool(stationary and residual <= 1e-8 and np.isfinite(ev.log_likelihood))
        record = {
            "start": start_index, "seed": start_seed, "source": "supplied" if supplied else "seeded_clr_lloyd",
            "initial_permutation": initial_permutation.tolist(),
            "parameters": {"pi": pi.tolist(), "alpha": alpha.tolist()},
            "active_safeguards": [
                {"coordinate": j, "value": float(value), "lower": low, "upper": high}
                for j, (value, (low, high)) in enumerate(zip(result.x, mapping.bounds))
                if value <= low + 1e-6 or value >= high - 1e-6
            ],
            "initial_log_likelihood": -float(objective(z0)[0]) * len(X),
            "log_likelihood": ev.log_likelihood, "optimizer_success": bool(result.success),
            "success": success, "gradient_norm": norm, "transformed_gradient_norm": transformed_norm,
            "constraint_residual": residual, "boundary_hit": boundary, "n_iter": int(result.nit),
            "message": str(result.message), "diagnostic_reason": reason,
        }
        records.append(record)
        candidates.append((success, ev.log_likelihood, pi, alpha, ev, record))
    # Prefer a validated stationary solution. Failed candidates remain visible.
    _, _, pi, alpha, ev, best = max(candidates, key=lambda item: (item[0], item[1]))
    return ReferenceFit(pi, alpha, ev.log_likelihood, ev.score, ev.information, ev.responsibilities,
                        best["success"], best["gradient_norm"], best["constraint_residual"], best["n_iter"],
                        records, hypothesis, component, best["transformed_gradient_norm"],
                        best["boundary_hit"], best["message"], best["diagnostic_reason"], tuple(range(K)))


def align_full_to_null(X, full, null, *, gradient_tolerance=1e-5):
    """Match an unrestricted fit to the null's labels after optimisation.

    A Hungarian assignment minimises summed squared Euclidean distances of
    alpha rows. Derivatives are recalculated in the resulting ALR coordinates.
    This is local label matching for a declared reference fit, not a solution
    to global identifiability or an unknown-label hypothesis.
    """
    if full.hypothesis != "unrestricted" or full.alpha.shape != null.alpha.shape:
        raise ValueError("Alignment requires a conformable unrestricted full fit")
    cost = np.sum((null.alpha[:, None, :] - full.alpha[None, :, :]) ** 2, axis=2)
    rows, columns = linear_sum_assignment(cost)
    permutation = np.empty(len(full.pi), dtype=int)
    permutation[rows] = columns
    pi, alpha = full.pi[permutation], full.alpha[permutation]
    ev = evaluate(X, pi, alpha)
    mapping = _Parameterisation(len(pi), alpha.shape[1], "unrestricted", null.component)
    z = mapping.encode(pi, alpha)
    _, _, J = mapping.decode(z)
    norm, transformed_norm, boundary, stationary, reason = _diagnostics(ev, J, z, mapping, gradient_tolerance)
    return replace(full, pi=pi, alpha=alpha, score=ev.score, information=ev.information,
                   responsibilities=ev.responsibilities, log_likelihood=ev.log_likelihood,
                   gradient_norm=norm, transformed_gradient_norm=transformed_norm,
                   boundary_hit=boundary, success=bool(full.success and stationary),
                   component=null.component, diagnostic_reason=reason,
                   label_permutation=tuple(int(j) for j in permutation))


def fit_pair(X, K, *, hypothesis, component=0, initial=None, seed=0,
             n_starts=5, max_iter=1000, gradient_tolerance=1e-5):
    """Return ``(null, full)``; the full search includes the feasible null fit.

    The full fit is matched to the null's component slots after optimisation;
    ``full.label_permutation`` records this local matching. The caller must
    require both success flags and check likelihood ordering
    before computing an LRT. Neither failed fits nor negative differences are
    silently discarded or clipped.
    """
    if hypothesis == "unrestricted":
        raise ValueError("fit_pair requires a constrained null hypothesis")
    null_seed, full_seed = np.random.SeedSequence(seed).generate_state(2)
    null = fit_reference(X, K, hypothesis=hypothesis, component=component, initial=initial,
                         seed=int(null_seed), n_starts=n_starts, max_iter=max_iter,
                         gradient_tolerance=gradient_tolerance)
    full = fit_reference(X, K, initial=(null.pi, null.alpha), component=component, seed=int(full_seed),
                         n_starts=n_starts, max_iter=max_iter, gradient_tolerance=gradient_tolerance)
    return null, align_full_to_null(X, full, null, gradient_tolerance=gradient_tolerance)
