"""Bounded general-K exact-likelihood fitting for the real-data revision.

This module does not change historical code or results. Ordinary EM uses the
previously verified weighted mean/precision M step. Restricted fits maximise
the restricted likelihood; equal precision is shared across *all* components.
Optimisation bounds are numerical safeguards, not an inferential parameter
space: a solution on a safeguard is ineligible for regular inference.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln, softmax

from .highdim_fitting import meanprecision_m_step
from .realdata_information import RealDataInformation, terms_from_logx

LOG_ALPHA_BOUNDS = (-12., 12.)
ETA_BOUNDS = (-20., 20.)
MEAN_LOGIT_BOUNDS = (-25., 25.)
LOG_TAU_BOUNDS = (-8., 25.)
DEFAULT_MAX_WORKING_BYTES = 8 * 1024**3
CONSTRAINTS = (None, "equal_weights", "equal_precision")


def constraint_jacobian(K, p, constraint):
    """Rows are derivatives in raw (weight ALR, alpha) coordinates."""
    if constraint not in CONSTRAINTS:
        raise ValueError("Unknown constraint")
    if constraint is None:
        return None
    if K < 2:
        raise ValueError("Equality tests require at least two components")
    J = np.zeros((K - 1, K - 1 + K * p))
    if constraint == "equal_weights":
        J[:, :K - 1] = np.eye(K - 1)
    else:
        for k in range(K - 1):
            J[k, K - 1 + k*p:K - 1 + (k+1)*p] = 1.
            J[k, K - 1 + (K-1)*p:] = -1.
    return J


def constraint_values(pi, alpha, constraint):
    if constraint == "equal_weights":
        return np.log(pi[:-1] / pi[-1])
    if constraint == "equal_precision":
        tau = alpha.sum(1)
        return tau[:-1] - tau[-1]
    if constraint is None:
        return np.empty(0)
    raise ValueError("Unknown constraint")


def _validate(X, K, max_working_bytes):
    from .realdata_information import check_shape
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a matrix")
    check_shape(X.shape, K, max_working_bytes=max_working_bytes)
    if (not np.all(np.isfinite(X)) or np.any(X <= 0)
            or not np.allclose(X.sum(1), 1., rtol=0, atol=1e-10)):
        raise ValueError("X must contain finite positive compositions summing to one")
    return X


def _parameters(pi, alpha, K, p):
    pi, alpha = np.asarray(pi, dtype=float), np.asarray(alpha, dtype=float)
    if pi.shape != (K,) or alpha.shape != (K, p):
        raise ValueError("Invalid parameter shapes")
    if (not np.all(np.isfinite(pi)) or not np.all(np.isfinite(alpha))
            or np.any(pi <= 0) or np.any(alpha <= 0)
            or not np.isclose(pi.sum(), 1., rtol=0, atol=1e-10)):
        raise ValueError("Parameters must be positive finite, with weights summing to one")
    return pi.copy(), alpha.copy()


def _project(pi, alpha, constraint):
    pi, alpha = pi.copy(), alpha.copy()
    if constraint == "equal_weights":
        pi[:] = 1. / len(pi)
    elif constraint == "equal_precision":
        tau = alpha.sum(1)
        shared = float(pi @ tau)
        alpha *= (shared / tau)[:, None]
    return pi, alpha


def data_start(X, logx, K, seed):
    """Seeded CLR K-means++/Lloyd and moments; no labels enter this function."""
    rng = np.random.default_rng(seed)
    Y = logx - logx.mean(1)[:, None]
    square = np.einsum("np,np->n", Y, Y)
    selected = [int(rng.integers(len(X)))]
    distance = np.maximum(0., square + square[selected[0]] - 2 * (Y @ Y[selected[0]]))
    for _ in range(1, K):
        index = (int(rng.choice(len(X), p=distance / distance.sum()))
                 if distance.sum() > 0 else int(rng.integers(len(X))))
        selected.append(index)
        distance = np.minimum(distance, np.maximum(0., square + square[index] - 2*(Y @ Y[index])))
    centres = Y[selected].copy()
    for _ in range(30):
        labels = np.argmin(square[:, None] + np.einsum("kp,kp->k", centres, centres)
                           - 2 * Y @ centres.T, axis=1)
        updated = np.array([Y[labels == k].mean(0) if np.any(labels == k)
                            else Y[int(rng.integers(len(X)))] for k in range(K)])
        if np.allclose(updated, centres, rtol=0, atol=1e-10):
            break
        centres = updated
    counts = np.bincount(labels, minlength=K)
    pi = (counts + .5) / (len(X) + .5*K)
    alpha = []
    for k in range(K):
        group = X[labels == k] if counts[k] >= 3 else X
        mu, variance = group.mean(0), group.var(0)
        use = variance > 0
        estimates = mu[use] * (1-mu[use]) / variance[use] - 1
        estimates = estimates[np.isfinite(estimates) & (estimates > 0)]
        tau = float(np.median(estimates)) if len(estimates) else float(X.shape[1])
        alpha.append(np.maximum(.02, mu * np.clip(tau, .2, 1e10)))
    alpha = np.array(alpha) * np.exp(rng.normal(0, .04, (K, X.shape[1])))
    return pi, alpha


def _encode(pi, alpha, constraint):
    eta = np.log(pi[:-1] / pi[-1])
    if constraint == "equal_weights":
        return np.log(alpha).ravel()
    if constraint == "equal_precision":
        mu = alpha / alpha.sum(1)[:, None]
        return np.r_[eta, np.log(alpha.sum(1).mean()), np.log(mu[:, :-1]/mu[:, -1:]).ravel()]
    return np.r_[eta, np.log(alpha).ravel()]


def _decode(z, K, p, constraint):
    if constraint == "equal_weights":
        return np.full(K, 1./K), np.exp(z).reshape(K, p)
    pi = softmax(np.r_[z[:K-1], 0.])
    if constraint == "equal_precision":
        mu = softmax(np.column_stack((z[K:].reshape(K, p-1), np.zeros(K))), axis=1)
        return pi, np.exp(z[K-1]) * mu
    return pi, np.exp(z[K-1:]).reshape(K, p)


def _chart_gradient(score, pi, alpha, constraint):
    K, p = alpha.shape
    ga = score[K-1:].reshape(K, p)
    if constraint == "equal_weights":
        return (alpha * ga).ravel()
    if constraint == "equal_precision":
        mu = alpha / alpha.sum(1)[:, None]
        gm = alpha[:, :-1] * (ga[:, :-1] - (mu*ga).sum(1)[:, None])
        return np.r_[score[:K-1], np.sum(alpha*ga), gm.ravel()]
    return np.r_[score[:K-1], (alpha*ga).ravel()]


def _bounds(K, p, constraint):
    if constraint == "equal_weights":
        return [LOG_ALPHA_BOUNDS] * (K*p)
    if constraint == "equal_precision":
        return [ETA_BOUNDS]*(K-1) + [LOG_TAU_BOUNDS] + [MEAN_LOGIT_BOUNDS]*(K*(p-1))
    return [ETA_BOUNDS]*(K-1) + [LOG_ALPHA_BOUNDS]*(K*p)


def _boundary(pi, alpha, constraint):
    z, bounds = _encode(pi, alpha, constraint), _bounds(*alpha.shape, constraint)
    raw_logalpha = np.log(alpha)
    return bool(any(value <= lo+1e-6 or value >= hi-1e-6 for value, (lo, hi) in zip(z, bounds))
                or np.any(raw_logalpha <= LOG_ALPHA_BOUNDS[0]+1e-6)
                or np.any(raw_logalpha >= LOG_ALPHA_BOUNDS[1]-1e-6))


def shared_precision_q(alpha, mean_logx, counts):
    """Exact weighted Q and raw shape gradient, with all component counts."""
    tau = alpha.sum(1)
    values = gammaln(tau) - gammaln(alpha).sum(1) + ((alpha-1)*mean_logx).sum(1)
    gradient = counts[:, None] * (digamma(tau)[:, None] - digamma(alpha) + mean_logx)
    return float(counts @ values), gradient


def shared_precision_m_step(mean_logx, counts, initial, *, tolerance=1e-8, max_iter=200):
    """Maximise Q over component means and one shared precision, jointly."""
    s, counts, alpha = np.asarray(mean_logx), np.asarray(counts), np.asarray(initial)
    K, p = alpha.shape
    if (s.shape != alpha.shape or counts.shape != (K,) or np.any(counts <= 0)
            or not np.all(np.isfinite(counts)) or not np.all(np.isfinite(s))
            or np.any(alpha <= 0) or not np.all(np.isfinite(alpha))):
        raise ValueError("Invalid shared-precision M-step inputs")
    pi = counts / counts.sum()
    _, alpha = _project(pi, alpha, "equal_precision")
    z0 = _encode(pi, alpha, "equal_precision")[K-1:]
    q0 = shared_precision_q(alpha, s, counts)[0]
    def objective(z):
        _, a = _decode(np.r_[np.zeros(K-1), z], K, p, "equal_precision")
        q, ga = shared_precision_q(a, s, counts)
        gradient = _chart_gradient(np.r_[np.zeros(K-1), ga.ravel()], pi, a, "equal_precision")[K-1:]
        return -(q-q0)/counts.sum(), -gradient/counts.sum()
    result = minimize(objective, z0, jac=True, method="L-BFGS-B",
                      bounds=_bounds(K, p, "equal_precision")[K-1:],
                      options={"maxiter": max_iter, "maxls": 50, "maxcor": 20,
                               "ftol": 1e-15, "gtol": tolerance})
    _, candidate = _decode(np.r_[np.zeros(K-1), result.x], K, p, "equal_precision")
    gain = shared_precision_q(candidate, s, counts)[0] - q0
    norm = float(np.max(np.abs(objective(result.x)[1])))
    if gain < -max(1e-8, 64*np.spacing(max(1., abs(q0)))):
        raise ValueError("Shared-precision M step decreased Q")
    return candidate, {"iterations": int(result.nit), "converged": norm <= tolerance,
                       "score_inf": norm, "Q_gain": float(gain), "optimizer_message": str(result.message)}


def _ll_tolerance(ll):
    if not np.isfinite(ll):
        return 0.
    return max(1e-8, 64*np.spacing(max(1., abs(ll))))


def _score_norm(info):
    value = float(info.quadratic_score())
    if not np.isfinite(value) or value < 0:
        raise ValueError("Invalid information-standardised score")
    return float(np.sqrt(value))


def _single_fit(X, logx, pi, alpha, *, constraint, em_max_iter, polish_max_iter,
                gradient_tolerance, max_working_bytes, evaluation_state):
    started = time.perf_counter()
    n, p = X.shape
    K = len(pi)
    J = constraint_jacobian(K, p, constraint)
    def remember(weights, shapes, likelihood):
        if (np.isfinite(likelihood) and np.all(np.isfinite(weights)) and np.all(np.isfinite(shapes))
                and np.all(weights > 0) and np.all(shapes > 0)
                and likelihood > evaluation_state.get("log_likelihood", -np.inf)):
            evaluation_state.update(pi=weights.copy(), alpha=shapes.copy(), log_likelihood=float(likelihood))
    trace, m_nonconverged, em_stop = [], 0, "iteration_limit"
    evaluation_state["em_trace"] = trace
    evaluation_state["phase"] = "em"
    for _ in range(em_max_iter):
        ll, gamma, _, _ = terms_from_logx(logx, pi, alpha)
        remember(pi, alpha, ll)
        trace.append(float(ll))
        counts = gamma.sum(0)
        if counts.min() < 1e-8:
            em_stop = "vanishing_component"
            break
        pi_new = np.full(K, 1./K) if constraint == "equal_weights" else counts/n
        sufficient = gamma.T @ logx / counts[:, None]
        if constraint == "equal_precision":
            alpha_new, diagnostic = shared_precision_m_step(sufficient, counts, alpha, max_iter=100)
            m_nonconverged += int(not diagnostic["converged"])
        else:
            alpha_new = np.empty_like(alpha)
            for k in range(K):
                alpha_new[k], diagnostic = meanprecision_m_step(sufficient[k], alpha[k], tolerance=1e-8, max_iter=30)
                m_nonconverged += int(not diagnostic["converged"])
        new_ll = terms_from_logx(logx, pi_new, alpha_new)[0]
        remember(pi_new, alpha_new, new_ll)
        if new_ll < ll - _ll_tolerance(ll):
            em_stop = "likelihood_decrease"
            break
        pi, alpha = pi_new, alpha_new
        if _boundary(pi, alpha, constraint):
            em_stop = "safeguard_boundary"
            break
        if abs(new_ll-ll) < 1e-7:
            em_stop = "likelihood_increment_small"
            break
    z0, bounds = _encode(pi, alpha, constraint), _bounds(K, p, constraint)
    evaluation_state["em_stop"] = em_stop
    evaluation_state["phase"] = "likelihood_polish"
    if any(not lo <= value <= hi for value, (lo, hi) in zip(z0, bounds)):
        raise ValueError("EM_outside_safeguards")
    offset_ll = terms_from_logx(logx, pi, alpha)[0]
    remember(pi, alpha, offset_ll)
    def objective(z):
        weights, shapes = _decode(z, K, p, constraint)
        ll, _, _, score = terms_from_logx(logx, weights, shapes)
        remember(weights, shapes, ll)
        return -(ll-offset_ll)/n, -_chart_gradient(score, weights, shapes, constraint)/n
    result = minimize(objective, z0, jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": polish_max_iter, "maxls": 50, "maxcor": 20,
                               "ftol": 1e-15, "gtol": 1e-10})
    pi, alpha = _decode(result.x, K, p, constraint)
    evaluation_state["phase"] = "information_validation"
    info, gradient_norm, reason, newton_steps = None, None, "information_not_positive_definite", 0
    try:
        info = RealDataInformation(X, pi, alpha, max_working_bytes=max_working_bytes, constraint_jacobian=J)
        gradient_norm = _score_norm(info)
        for _ in range(5):
            if gradient_norm <= gradient_tolerance:
                break
            direction = info.solve(info.score)
            accepted = False
            for step in (1., .5, .25, .125):
                candidate_pi = softmax(np.r_[np.log(pi[:-1]/pi[-1]) + step*direction[:K-1], 0.])
                candidate_alpha = alpha + step*direction[K-1:].reshape(K, p)
                if np.any(candidate_alpha <= 0):
                    continue
                # Both restrictions are linear in raw coordinates; this only
                # removes floating-point accumulation, not a null projection.
                if constraint == "equal_weights":
                    candidate_pi[:] = 1./K
                elif constraint == "equal_precision":
                    candidate_alpha *= (candidate_alpha.sum(1).mean()/candidate_alpha.sum(1))[:, None]
                if _boundary(candidate_pi, candidate_alpha, constraint):
                    continue
                # Release a previously rejected operator before constructing
                # another; the budget covers current and candidate operators.
                candidate_info = None
                try:
                    candidate_info = RealDataInformation(X, candidate_pi, candidate_alpha,
                        max_working_bytes=max_working_bytes, constraint_jacobian=J)
                    remember(candidate_pi, candidate_alpha, candidate_info.log_likelihood)
                    candidate_norm = _score_norm(candidate_info)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                if (candidate_info.log_likelihood >= info.log_likelihood - _ll_tolerance(info.log_likelihood)
                        and candidate_norm < gradient_norm):
                    pi, alpha, info, gradient_norm = candidate_pi, candidate_alpha, candidate_info, candidate_norm
                    newton_steps += 1
                    accepted = True
                    break
            if not accepted:
                break
        reason = ("safeguard_boundary" if _boundary(pi, alpha, constraint) else
                  "tangent_score_exceeds_tolerance" if gradient_norm > gradient_tolerance else "ok")
    except (ValueError, np.linalg.LinAlgError) as exc:
        reason = str(exc)
    ll, _, _, score = terms_from_logx(logx, pi, alpha)
    remember(pi, alpha, ll)
    if evaluation_state["log_likelihood"] > ll + _ll_tolerance(ll):
        reason = "higher_feasible_evaluation_unresolved"
    record = {"success": reason == "ok", "reason": reason, "pi": pi, "alpha": alpha,
              "log_likelihood": float(ll), "gradient_norm": gradient_norm,
              "gradient_tolerance": gradient_tolerance, "constraint": constraint,
              "constraint_residual": constraint_values(pi, alpha, constraint).tolist(),
              "chart_score_inf": float(np.max(np.abs(_chart_gradient(score, pi, alpha, constraint)))),
              "raw_score_inf": float(np.max(np.abs(score))), "em_trace": trace,
              "em_stop": em_stop, "m_step_nonconverged": m_nonconverged,
              "optimizer_success": bool(result.success), "optimizer_status": int(result.status),
              "optimizer_message": str(result.message), "optimizer_iterations": int(result.nit),
              "optimizer_evaluations": int(result.nfev), "newton_steps": newton_steps,
              "best_evaluated_log_likelihood": evaluation_state["log_likelihood"],
              "elapsed_seconds": time.perf_counter()-started}
    return record, info


@dataclass
class FitResult:
    pi: np.ndarray
    alpha: np.ndarray
    log_likelihood: float
    success: bool
    reason: str
    gradient_norm: float | None
    starts: list
    information: RealDataInformation | None
    constraint: str | None


def fit(X, K=2, *, seed, n_starts=2, initial=None, constraint=None,
        em_max_iter=100, polish_max_iter=1000, gradient_tolerance=1e-5,
        max_working_bytes=DEFAULT_MAX_WORKING_BYTES, on_start=None, on_finish=None):
    """Fit with a fixed start budget; an optional saved initial uses one start.

    All starts are retained, including numerical failures. A higher unresolved
    feasible likelihood prevents a lower fitted candidate being called valid.
    Timeouts propagate so an external deadline stops the entire task.
    """
    X = _validate(X, K, max_working_bytes)
    if constraint not in CONSTRAINTS or (constraint is not None and K < 2):
        raise ValueError("Invalid constraint for K")
    if constraint is not None:
        from .realdata_information import check_shape
        check_shape(X.shape, K, max_working_bytes=max_working_bytes, constraint_count=K-1)
    if isinstance(n_starts, bool) or not isinstance(n_starts, (int, np.integer)) or n_starts < 1:
        raise ValueError("n_starts must be a positive integer")
    if em_max_iter < 0 or polish_max_iter < 1 or gradient_tolerance <= 0:
        raise ValueError("Invalid optimisation budget or tolerance")
    p = X.shape[1]
    if initial is not None:
        initial = _parameters(*initial, K, p)
    logx = np.log(X)
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(n_starts)]
    starts, candidates = [], []
    for index, start_seed in enumerate(seeds):
        if on_start is not None:
            on_start(index, start_seed)
        started = time.perf_counter()
        state = {}
        source = "supplied_initial" if index == 0 and initial is not None else "data_derived"
        try:
            pi, alpha = initial if source == "supplied_initial" else data_start(X, logx, K, start_seed)
            pi, alpha = _project(pi, alpha, constraint)
            ll = terms_from_logx(logx, pi, alpha)[0]
            state.update(pi=pi.copy(), alpha=alpha.copy(), log_likelihood=float(ll))
            record, info = _single_fit(X, logx, pi, alpha, constraint=constraint,
                em_max_iter=em_max_iter, polish_max_iter=polish_max_iter,
                gradient_tolerance=gradient_tolerance, max_working_bytes=max_working_bytes,
                evaluation_state=state)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            info = None
            record = {"success": False, "reason": f"{type(exc).__name__}: {exc}",
                      "pi": state.get("pi"), "alpha": state.get("alpha"),
                      "log_likelihood": state.get("log_likelihood", -np.inf),
                      "gradient_norm": None, "constraint": constraint,
                      "em_trace": state.get("em_trace", []), "em_stop": state.get("em_stop"),
                      "failure_phase": state.get("phase", "initialisation"),
                      "elapsed_seconds": time.perf_counter()-started}
        record.update(start=index, seed=start_seed, source=source,
                      best_evaluated_log_likelihood=state.get("log_likelihood", -np.inf))
        starts.append(record)
        # Information operators can be large. Preserve start parameters and
        # diagnostics, then rebuild only the selected final operator.
        candidates.append((record, None, state))
        info = None
        if on_finish is not None:
            on_finish(record)
    valid = [item for item in candidates if item[0]["success"]]
    best = max(valid or candidates, key=lambda item: item[0]["log_likelihood"])
    record, info, state = best
    highest = max(candidates, key=lambda item: item[2].get("log_likelihood", -np.inf))
    best_ll = record["log_likelihood"]
    if highest[2].get("log_likelihood", -np.inf) > best_ll + _ll_tolerance(best_ll):
        state = highest[2]
        return FitResult(state["pi"], state["alpha"], state["log_likelihood"], False,
                         "higher_feasible_start_unresolved", None, starts, None, constraint)
    if record["pi"] is None:
        # No evaluated parameters exist; preserve the complete diagnostics.
        return FitResult(np.full(K, np.nan), np.full((K, p), np.nan), float(best_ll),
                         False, record["reason"], None, starts, None, constraint)
    if record["success"]:
        info = RealDataInformation(X, record["pi"], record["alpha"],
            max_working_bytes=max_working_bytes,
            constraint_jacobian=constraint_jacobian(K, p, constraint))
    return FitResult(record["pi"], record["alpha"], float(best_ll), record["success"],
                     record["reason"], record["gradient_norm"], starts, info, constraint)
