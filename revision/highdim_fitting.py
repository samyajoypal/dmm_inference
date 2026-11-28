"""Bounded exact-likelihood mean/precision EM for the approved K=2 pilot.

This is an explicitly recorded acceleration of the historical meanprecision
method: cache weighted log-data sufficient statistics; optimise the precision
and simplex mean with safeguarded Newton steps; check actual score convergence.
The Dirichlet density is exact. No Stirling/moment likelihood approximation is
used. Moments are used only for data-derived starting values. Final limited-
memory optimisation and structured Newton polishing use the same likelihood.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln, polygamma

from .highdim_information import StructuredInformation, terms_from_logx, validate


LOG_ALPHA_BOUNDS = (-12., 12.)
ETA_BOUNDS = (-20., 20.)


def dirichlet_q(alpha, mean_logx):
    return float(gammaln(alpha.sum())-gammaln(alpha).sum()+(alpha-1.)@mean_logx)


def meanprecision_m_step(mean_logx, initial, *, tolerance=1e-9, max_iter=100):
    """Maximise the exact weighted Dirichlet Q via precision/mean coordinates.

    mean_logx is the responsibility-weighted mean of log X. No data matrix is
    copied or multiplied inside these iterations. The mean Newton direction
    has exactly zero sum; precision updates keep that mean fixed.
    """
    s, alpha = np.asarray(mean_logx, dtype=float), np.array(initial, dtype=float)
    if s.shape != alpha.shape or np.any(alpha <= 0) or not np.all(np.isfinite(s)):
        raise ValueError("Invalid M-step inputs")
    history = [dirichlet_q(alpha, s)]
    for iteration in range(max_iter):
        tau = float(alpha.sum())
        mu = alpha/tau
        for _ in range(30):
            first = float(digamma(tau)-mu@digamma(tau*mu)+mu@s)
            second = float(polygamma(1, tau)-(mu*mu)@polygamma(1, tau*mu))
            if second >= 0 or not np.isfinite(second):
                raise ValueError("Invalid precision curvature")
            direction = -first/second
            if abs(direction)/tau < tolerance:
                break
            old_q = dirichlet_q(tau*mu, s)
            step = 1.
            accepted = False
            for _ in range(40):
                candidate_tau = tau+step*direction
                if candidate_tau > 0:
                    q = dirichlet_q(candidate_tau*mu, s)
                    if q >= old_q-16*np.spacing(max(1., abs(old_q))):
                        tau = candidate_tau
                        accepted = True
                        break
                step *= .5
            if not accepted:
                break
        alpha = tau*mu
        for _ in range(30):
            inverse_hessian = 1./polygamma(1, alpha)
            gradient = s-digamma(alpha)
            multiplier = float((inverse_hessian@gradient)/inverse_hessian.sum())
            direction = inverse_hessian*(gradient-multiplier)
            if np.max(np.abs(direction)/alpha) < tolerance:
                break
            old_q = dirichlet_q(alpha, s)
            step = 1.
            accepted = False
            for _ in range(40):
                candidate = alpha+step*direction
                if np.all(candidate > 0):
                    candidate *= tau/candidate.sum()
                    q = dirichlet_q(candidate, s)
                    if q >= old_q-16*np.spacing(max(1., abs(old_q))):
                        alpha = candidate
                        accepted = True
                        break
                step *= .5
            if not accepted:
                break
        history.append(dirichlet_q(alpha, s))
        score = digamma(alpha.sum())-digamma(alpha)+s
        if np.max(np.abs(alpha*score)) <= tolerance:
            return alpha, {"iterations": iteration+1, "score_inf": float(np.max(np.abs(alpha*score))),
                           "converged": True, "Q_gain": history[-1]-history[0]}
    score = digamma(alpha.sum())-digamma(alpha)+s
    return alpha, {"iterations": max_iter, "score_inf": float(np.max(np.abs(alpha*score))),
                   "converged": False, "Q_gain": history[-1]-history[0]}


def data_start(X, logx, seed):
    """Seeded CLR Lloyd clustering and moments; no generating labels/parameters."""
    rng = np.random.default_rng(seed)
    Y = logx-logx.mean(1)[:, None]
    square = np.einsum("np,np->n", Y, Y)
    first = int(rng.integers(len(X)))
    distance = np.maximum(0., square+square[first]-2*(Y@Y[first]))
    second = int(rng.choice(len(X), p=distance/distance.sum())) if distance.sum() > 0 else (first+1)%len(X)
    centres = Y[[first, second]].copy()
    for _ in range(30):
        labels = np.argmin(square[:, None]+np.einsum("kp,kp->k", centres, centres)-2*Y@centres.T, axis=1)
        updated = np.array([Y[labels == k].mean(0) if np.any(labels == k) else Y[int(rng.integers(len(X)))] for k in range(2)])
        if np.allclose(updated, centres, rtol=0, atol=1e-10):
            break
        centres = updated
    counts = np.bincount(labels, minlength=2)
    weights = (counts+.5)/(len(X)+1.)
    alpha = []
    for k in range(2):
        group = X[labels == k] if counts[k] >= 3 else X
        mu, variance = group.mean(0), group.var(0)
        usable = variance > 0
        estimates = mu[usable]*(1-mu[usable])/variance[usable]-1
        positive = estimates[np.isfinite(estimates) & (estimates > 0)]
        tau = float(np.median(positive)) if len(positive) else float(X.shape[1])
        alpha.append(np.maximum(.02, mu*np.clip(tau, .2, 1e10)))
    alpha = np.array(alpha)*np.exp(rng.normal(0, .04, (2, X.shape[1])))
    return weights, alpha


def _encode(pi, alpha, fixed):
    return np.r_[np.log(pi[0]/pi[1]), np.log(alpha if fixed is None else alpha[1:]).ravel()]


def _decode(z, p, fixed):
    weight = expit(z[0])
    alpha = np.exp(z[1:]).reshape(2 if fixed is None else 1, p)
    if fixed is not None:
        alpha = np.vstack((fixed, alpha))
    return np.array([weight, 1-weight]), alpha


def _boundary(pi, alpha, fixed):
    z = _encode(pi, alpha, fixed)
    return bool(abs(z[0]) >= ETA_BOUNDS[1]-1e-6 or np.any(z[1:] <= LOG_ALPHA_BOUNDS[0]+1e-6)
                or np.any(z[1:] >= LOG_ALPHA_BOUNDS[1]-1e-6))


def _single_fit(X, logx, pi, alpha, *, fixed=None, em_max_iter=100,
                polish_max_iter=1000, gradient_tolerance=1e-5, evaluation_state=None):
    started = time.perf_counter()
    n, p = X.shape
    pi, alpha = np.array(pi), np.array(alpha)
    if fixed is not None:
        alpha[0] = fixed
    if evaluation_state is None:
        evaluation_state = {}
    def remember(weights, shapes, likelihood):
        # Retain the best evaluated feasible point even if a later numerical
        # operation fails. This is diagnostic evidence, not a converged fit.
        if (np.isfinite(likelihood) and np.all(np.isfinite(weights))
                and np.all(np.isfinite(shapes)) and np.all(weights > 0)
                and np.all(shapes > 0)
                and likelihood > evaluation_state.get("log_likelihood", -np.inf)):
            evaluation_state.update({"pi": weights.copy(), "alpha": shapes.copy(),
                                     "log_likelihood": float(likelihood)})
    trace, m_step_nonconverged = [], 0
    for em_iteration in range(em_max_iter):
        ll, gamma, _, score = terms_from_logx(logx, pi, alpha)
        remember(pi, alpha, ll)
        trace.append(ll)
        counts = gamma.sum(0)
        if counts.min() < 1e-8:
            break
        pi_new = counts/n
        sufficient = gamma.T@logx/counts[:, None]
        alpha_new = alpha.copy()
        for k in ((0, 1) if fixed is None else (1,)):
            alpha_new[k], diagnostic = meanprecision_m_step(sufficient[k], alpha[k], tolerance=1e-8, max_iter=30)
            m_step_nonconverged += int(not diagnostic["converged"])
        new_ll = terms_from_logx(logx, pi_new, alpha_new)[0]
        remember(pi_new, alpha_new, new_ll)
        if new_ll < ll-max(1e-8, 64*np.spacing(max(1., abs(ll)))):
            break
        pi, alpha = pi_new, alpha_new
        if _boundary(pi, alpha, fixed):
            break
        if abs(new_ll-ll) < 1e-7:
            break
    z0 = _encode(pi, alpha, fixed)
    bounds = [ETA_BOUNDS]+[LOG_ALPHA_BOUNDS]*(len(z0)-1)
    if any(not low <= value <= high for value, (low, high) in zip(z0, bounds)):
        return {"success": False, "pi": pi, "alpha": alpha, "log_likelihood": terms_from_logx(logx, pi, alpha)[0],
                "reason": "EM_outside_safeguards", "gradient_norm": None,
                "gradient_tolerance": gradient_tolerance,
                "elapsed_seconds": time.perf_counter()-started}, None
    offset_ll = terms_from_logx(logx, pi, alpha)[0]

    def objective(z):
        weights, shapes = _decode(z, p, fixed)
        ll, _, _, raw_score = terms_from_logx(logx, weights, shapes)
        remember(weights, shapes, ll)
        gradient = np.r_[raw_score[0], (raw_score[1:].reshape(2, p)*shapes).ravel()]
        if fixed is not None:
            gradient = np.r_[gradient[0], gradient[1+p:]]
        return -(ll-offset_ll)/n, -gradient/n

    result = minimize(objective, z0, method="L-BFGS-B", jac=True, bounds=bounds,
                      options={"maxiter": polish_max_iter, "maxls": 50, "maxcor": 20,
                               "ftol": 1e-15, "gtol": 1e-10})
    pi, alpha = _decode(result.x, p, fixed)
    active = (0, 1) if fixed is None else (1,)
    info, gradient_norm, reason, newton_steps = None, None, "information_not_positive_definite", 0
    try:
        info = StructuredInformation(X, pi, alpha, active_components=active)
        gradient_norm = float(np.sqrt(info.quadratic_score()))
        # Exact observed-information Newton correction avoids premature relative
        # likelihood stopping when p makes the log likelihood numerically large.
        for _ in range(3):
            if gradient_norm <= gradient_tolerance:
                break
            direction = info.solve(info.score)
            accepted = False
            for step in (1., .5, .25):
                candidate_eta = np.log(pi[0]/pi[1])+step*direction[0]
                candidate_pi = np.array([expit(candidate_eta), expit(-candidate_eta)])
                candidate_alpha = alpha.copy()
                pos = 1
                for k in active:
                    candidate_alpha[k] += step*direction[pos:pos+p]
                    pos += p
                if np.any(candidate_alpha <= 0) or _boundary(candidate_pi, candidate_alpha, fixed):
                    continue
                try:
                    candidate_info = StructuredInformation(X, candidate_pi, candidate_alpha, active_components=active)
                    remember(candidate_pi, candidate_alpha, candidate_info.log_likelihood)
                    candidate_norm = float(np.sqrt(candidate_info.quadratic_score()))
                except ValueError:
                    continue
                tolerance = max(1e-8, 64*np.spacing(max(1., abs(info.log_likelihood))))
                if candidate_info.log_likelihood >= info.log_likelihood-tolerance and candidate_norm < gradient_norm:
                    pi, alpha, info, gradient_norm = candidate_pi, candidate_alpha, candidate_info, candidate_norm
                    newton_steps += 1
                    accepted = True
                    break
            if not accepted:
                break
        reason = ("safeguard_boundary" if _boundary(pi, alpha, fixed) else
                  "tangent_score_exceeds_tolerance" if gradient_norm > gradient_tolerance else "ok")
    except ValueError as exc:
        reason = str(exc)
    ll = terms_from_logx(logx, pi, alpha)[0]
    remember(pi, alpha, ll)
    record = {"success": reason == "ok", "pi": pi, "alpha": alpha, "log_likelihood": ll,
              "reason": reason, "gradient_norm": gradient_norm, "gradient_tolerance": gradient_tolerance,
              "em_iterations": len(trace), "em_log_likelihood_trace": trace,
              "M_step_iteration_caps": m_step_nonconverged, "lbfgs_success": bool(result.success),
              "lbfgs_message": str(result.message), "lbfgs_iterations": int(result.nit),
              "structured_information_reciprocal_condition": float(info.reciprocal_condition) if info is not None else None,
              "highest_evaluated_log_likelihood": evaluation_state.get("log_likelihood"),
              "structured_newton_steps": newton_steps, "elapsed_seconds": time.perf_counter()-started}
    return record, info


@dataclass
class PilotFit:
    pi: np.ndarray
    alpha: np.ndarray
    log_likelihood: float
    success: bool
    reason: str
    gradient_norm: float | None
    starts: list
    information: StructuredInformation | None


def fit(X, *, seed, fixed_alpha=None, n_starts=4, initial=None,
        em_max_iter=100, polish_max_iter=1000, gradient_tolerance=1e-5,
        on_start=None, on_finish=None):
    X = np.asarray(X, dtype=float)
    validate(X, np.array([.5, .5]), np.ones((2, X.shape[1])))
    if not 1 <= n_starts <= 10:
        raise ValueError("Use 1..10 starts")
    if fixed_alpha is not None:
        fixed_alpha = np.asarray(fixed_alpha, dtype=float)
        if fixed_alpha.shape != (X.shape[1],) or np.any(fixed_alpha <= 0):
            raise ValueError("Invalid fixed component")
        if n_starts % 2:
            raise ValueError("Restricted fitting requires an even number of starts to cover both assignments")
    logx = np.log(X)
    restricted = fixed_alpha is not None
    seeds = np.random.SeedSequence(seed).generate_state(n_starts//2 if restricted else n_starts)
    records, best_record, best_info = [], None, None
    baseline = None
    for index in range(n_starts):
        baseline_index = index//2 if restricted else index
        start_seed = seeds[baseline_index]
        if on_start is not None:
            on_start(index, int(start_seed))
        supplied = initial is not None and baseline_index == 0
        if not restricted or index % 2 == 0:
            baseline = initial if supplied else data_start(X, logx, int(start_seed))
        # A restricted pair must share the same starting partition. Copy before
        # fitting so one optimisation cannot mutate the other orientation.
        pi, alpha = (np.array(value, copy=True) for value in baseline)
        if restricted and index % 2:
            pi, alpha = pi[::-1], alpha[::-1]
        diagnostic_alpha = np.array(alpha, copy=True)
        if fixed_alpha is not None:
            diagnostic_alpha[0] = fixed_alpha
        evaluation_state = {"pi": np.array(pi, copy=True), "alpha": diagnostic_alpha,
                            "log_likelihood": terms_from_logx(logx, pi, diagnostic_alpha)[0]}
        attempt_started = time.perf_counter()
        try:
            record, info = _single_fit(X, logx, pi, alpha, fixed=fixed_alpha,
                                      em_max_iter=em_max_iter, polish_max_iter=polish_max_iter,
                                      gradient_tolerance=gradient_tolerance,
                                      evaluation_state=evaluation_state)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, OverflowError, ZeroDivisionError) as exc:
            # TimeoutError is intentionally not caught: the application deadline
            # must stop the whole task, rather than start another optimisation.
            record = {"success": False, **evaluation_state,
                      "reason": f"numerical_exception: {type(exc).__name__}: {exc}",
                      "parameters_status": "highest_finite_evaluated_point_before_exception",
                      "gradient_norm": None, "gradient_tolerance": gradient_tolerance,
                      "elapsed_seconds": time.perf_counter()-attempt_started}
            info = None
        # Every exit path has the same diagnostic schema, including numerical
        # and safeguard failures that never reach an information calculation.
        record.setdefault("gradient_norm", None)
        record.setdefault("gradient_tolerance", gradient_tolerance)
        if restricted:
            feasible_ll = float(evaluation_state["log_likelihood"])
            tolerance = max(1e-8, 64*np.spacing(max(1., abs(feasible_ll))))
            record["highest_evaluated_log_likelihood"] = feasible_ll
            record["feasible_likelihood_tolerance"] = tolerance
            if feasible_ll > record["log_likelihood"]+tolerance:
                record.update({"optimizer_returned_log_likelihood": record["log_likelihood"],
                               "optimizer_returned_success": record["success"],
                               "optimizer_returned_reason": record["reason"],
                               **evaluation_state, "success": False,
                               "reason": "restricted_likelihood_below_evaluated_feasible_point",
                               "parameters_status": "highest_finite_evaluated_point",
                               "gradient_norm": None})
                info = None
        record.update({"start_index": index, "start_seed": int(start_seed), "supplied": supplied,
                       "baseline_index": baseline_index,
                       "assignment_pair": baseline_index if restricted else None,
                       "initial_permutation": [1, 0] if restricted and index % 2 else [0, 1]})
        records.append(record)
        if on_finish is not None:
            on_finish(record)
        if best_record is None or record["log_likelihood"] > best_record["log_likelihood"]:
            best_record, best_info = record, info
    # A higher failed candidate is retained and invalidates the chosen result;
    # do not hide a boundary or unresolved solution by selecting a lower one.
    return PilotFit(best_record["pi"], best_record["alpha"], best_record["log_likelihood"],
                    best_record["success"], best_record["reason"], best_record["gradient_norm"],
                    records, best_info)
