"""Fixed-budget application K selection with complete-grid reporting.

This module does not modify the fitting engine or any archived result.  It
reports finite interior local solutions, not global mixture maximum likelihood
estimates.  Failed/boundary candidates stay visible; no singleton exception
from the simulation studies is transferred to these applications.
"""
from __future__ import annotations

import numpy as np

from .realdata_fitting import (ETA_BOUNDS, LOG_ALPHA_BOUNDS, fit)
from .realdata_information import check_shape, terms_from_logx


POLICY = "realdata-numerical-finite-interior-v1"
STRICT_POLICY = "realdata-numerical-finite-interior-min-effective-count-5-v1"
STRICT_MIN_EFFECTIVE_COUNT = 5.
DEFAULT_MAX_WORKING_BYTES = 10 * 1024**3


def start_budget(K):
    if isinstance(K, (bool, np.bool_)) or not isinstance(K, (int, np.integer)) or not 1 <= K <= 6:
        raise ValueError("The approved component grid is K=1..6")
    return 1 if K == 1 else 6 if K == 2 else 5


def _finite(value):
    return value is not None and np.isscalar(value) and np.isfinite(value)


def _roundoff(value):
    return max(1e-8, 64 * np.spacing(max(1., abs(value)))) if _finite(value) else 0.


def information_criteria(log_likelihood, gamma, p):
    """Ordinary BIC and entropy-based ICL, lower is better, on one fixed matrix."""
    gamma = np.asarray(gamma, dtype=float)
    if (gamma.ndim != 2 or len(gamma) < 2 or gamma.shape[1] < 1
            or not np.all(np.isfinite(gamma)) or np.any(gamma < 0)
            or not np.allclose(gamma.sum(1), 1., atol=1e-10, rtol=0)
            or not _finite(log_likelihood)
            or isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, np.integer)) or p < 2):
        raise ValueError("Invalid likelihood, responsibilities or dimension")
    positive = gamma > 0
    entropy = float(-np.sum(gamma[positive] * np.log(gamma[positive])))
    N, K = gamma.shape
    q = K*p+K-1
    bic = float(-2*log_likelihood+q*np.log(N))
    icl = float(bic+2*entropy)
    if not np.isfinite(bic) or not np.isfinite(icl):
        raise ValueError("Nonfinite information criterion")
    return {"N": N, "p": int(p), "K": K, "q": q, "entropy": entropy,
            "bic": bic, "icl": icl,
            "definitions": "q=K*p+K-1; BIC=-2*logL+q*logN; ICL=BIC+2*sum(-gamma*loggamma)"}


def point_diagnostics(logx, pi, alpha):
    """Likelihood/support diagnostics only, with no covariance allocation."""
    pi, alpha = np.asarray(pi, float), np.asarray(alpha, float)
    ll, gamma, _, score = terms_from_logx(logx, pi, alpha)
    K, p = alpha.shape
    counts = gamma.sum(0)
    maximum = gamma.max(0)
    off_mass = np.maximum(0., counts-maximum)  # rounding-only diagnostic; never a variance repair
    eta = np.log(pi[:-1]/pi[-1])
    logs = np.log(alpha)
    lower_shape = np.flatnonzero(np.any(logs <= LOG_ALPHA_BOUNDS[0]+1e-6, axis=1)).tolist()
    upper_shape = np.flatnonzero(np.any(logs >= LOG_ALPHA_BOUNDS[1]-1e-6, axis=1)).tolist()
    weight_boundary = bool(np.any(eta <= ETA_BOUNDS[0]+1e-6) or np.any(eta >= ETA_BOUNDS[1]-1e-6))
    pairs = []
    for i in range(K):
        for j in range(i+1, K):
            distance = float(np.linalg.norm(alpha[i]-alpha[j])/max(np.linalg.norm(alpha[i]), np.linalg.norm(alpha[j])))
            pairs.append({"components": [i, j], "relative_shape_distance": distance,
                          "nearly_identical_shapes_diagnostic_only": distance <= 1e-10})
    diagnostic = {
        "effective_counts": counts, "minimum_effective_count": float(counts.min()),
        "hard_counts": np.bincount(gamma.argmax(1), minlength=K),
        "largest_responsibilities": maximum, "off_single_observation_mass": off_mass,
        "relative_off_single_observation_mass": np.divide(off_mass, maximum, out=np.full(K, np.inf), where=maximum > 0),
        "single_observation_support_diagnostic_only": ((counts <= 1+1e-6) & (off_mass <= maximum*1e-6)).tolist(),
        "radial_precision_scores": np.sum(alpha*score[K-1:].reshape(K, p), axis=1),
        "lower_shape_boundary_components": lower_shape, "upper_shape_boundary_components": upper_shape,
        "weight_boundary": weight_boundary,
        "boundary_hit": bool(lower_shape or upper_shape or weight_boundary),
        "log_shape_minimum": float(logs.min()), "log_shape_maximum": float(logs.max()),
        "component_shape_pairs": pairs,
        "strict_effective_count_pass": bool(counts.min() >= STRICT_MIN_EFFECTIVE_COUNT),
        "raw_score_max_abs": float(np.max(np.abs(score))),
    }
    return ll, gamma, diagnostic


def run_selection(X, K, *, seed, initial=None, prior_pilot_reference=None,
                  max_working_bytes=DEFAULT_MAX_WORKING_BYTES, on_start=None, on_finish=None,
                  em_max_iter=100, polish_max_iter=1000, gradient_tolerance=1e-5):
    """Fit one declared K with the fixed start budget and retain every attempt.

    K=2 uses the unchanged archived parameter pair followed by five fresh
    data-derived starts. Other K values never receive labels or prior fits.
    The optional previous K=2 pilot optimum is a regression check, not a new
    start or a silent replacement for an unsuccessful current search.

    The caller supplies the deadline, Slurm guards and checkpoint callbacks.
    Both callbacks use the existing fitter signatures. The returned full start
    records additionally include posterior-support/boundary diagnostics.
    """
    n_starts = start_budget(K)
    estimate = check_shape(np.shape(X), K, max_working_bytes=max_working_bytes)
    X = np.asarray(X, dtype=float)
    if (K == 2) != (initial is not None):
        raise ValueError("Exactly K=2 requires the archived warm start; other K use fresh starts only")
    if prior_pilot_reference is not None:
        if K != 2:
            raise ValueError("The pilot reference is only defined for K=2")
        if (not prior_pilot_reference.get("success")
                or not _finite(prior_pilot_reference.get("log_likelihood"))
                or not _finite(prior_pilot_reference.get("gradient_norm"))
                or not 0 <= prior_pilot_reference["gradient_norm"] <= gradient_tolerance):
            raise ValueError("The retained pilot reference must be numerically accepted")
    fitted = fit(X, K, seed=seed, n_starts=n_starts, initial=initial,
                 max_working_bytes=max_working_bytes, on_start=on_start, on_finish=on_finish,
                 em_max_iter=em_max_iter, polish_max_iter=polish_max_iter,
                 gradient_tolerance=gradient_tolerance)
    # Release the potentially large information operator before per-start
    # diagnostics, which need only likelihood and posterior calculations.
    fitted.information = None
    logx = np.log(np.asarray(X, dtype=float))
    reasons = [] if fitted.success else [fitted.reason]
    if len(fitted.starts) != n_starts:
        reasons.append("incomplete_start_budget")
    if any(not _finite(s.get("log_likelihood")) for s in fitted.starts):
        reasons.append("missing_or_nonfinite_start_likelihood")
    record = {"method": "dmm", "K": int(K), "policy": POLICY, "n_starts_planned": n_starts,
              "start_policy": ["archived_warm_start", "five_fresh_data_derived"] if K == 2 else [f"{n_starts}_fresh_data_derived"],
              "seed": int(seed), "pi": fitted.pi, "alpha": fitted.alpha,
              "log_likelihood": float(fitted.log_likelihood), "gradient_norm": fitted.gradient_norm,
              "gradient_tolerance": gradient_tolerance, "native_fit_success": bool(fitted.success),
              "native_fit_reason": fitted.reason, "starts": fitted.starts,
              "resource_estimate": estimate, "gamma": None, "bic": None, "icl": None,
              "entropy": None, "q": K*X.shape[1]+K-1,
              "interpretation": "Numerically checked finite interior local solution; not a global-MLE or BIC/ICL consistency claim."}
    try:
        ll, gamma, diagnostic = point_diagnostics(logx, fitted.pi, fitted.alpha)
        if abs(ll-fitted.log_likelihood) > _roundoff(ll):
            reasons.append("selected_likelihood_replay_mismatch")
        record.update(information_criteria(ll, gamma, X.shape[1]))
        record.update(gamma=gamma, diagnostics=diagnostic,
                      tau=np.asarray(fitted.alpha).sum(1),
                      mu=np.asarray(fitted.alpha)/np.asarray(fitted.alpha).sum(1)[:, None])
        if diagnostic["boundary_hit"]:
            reasons.append("selected_parameter_boundary")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        record["diagnostics"] = {"error": f"{type(exc).__name__}: {exc}", "strict_effective_count_pass": False}
        reasons.append("selected_point_diagnostics_unavailable")
    reference = {"available": prior_pilot_reference is not None}
    if prior_pilot_reference is not None:
        prior_ll = float(prior_pilot_reference["log_likelihood"])
        difference = fitted.log_likelihood-prior_ll
        acceptable = _finite(difference) and difference >= -_roundoff(prior_ll)
        reference.update(log_likelihood=prior_ll, gradient_norm=prior_pilot_reference["gradient_norm"],
                         current_minus_pilot_log_likelihood=float(difference), regression_check_pass=bool(acceptable),
                         source=prior_pilot_reference.get("source"), source_sha256=prior_pilot_reference.get("source_sha256"),
                         action="Reference comparison only; no replacement, refit or extra start")
        if not acceptable:
            reasons.append("below_previously_validated_K2_pilot")
    record["prior_pilot_reference"] = reference
    for start in record["starts"]:
        try:
            ll, _, diagnostic = point_diagnostics(logx, start["pi"], start["alpha"])
            diagnostic["saved_likelihood_replay_matches"] = bool(_finite(start.get("log_likelihood")) and abs(ll-start["log_likelihood"]) <= _roundoff(ll))
            start["posterior_support_diagnostics"] = diagnostic
        except (KeyError, TypeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            start["posterior_support_diagnostics"] = {"error": f"{type(exc).__name__}: {exc}"}
    record["blocking_reasons"] = sorted(set(reasons))
    record["point_valid"] = not record["blocking_reasons"]
    record["reason"] = "ok" if record["point_valid"] else "; ".join(record["blocking_reasons"])
    record["policy_sensitivity"] = {
        POLICY: {"point_valid": record["point_valid"], "blocking_reasons": record["blocking_reasons"]},
        STRICT_POLICY: {"point_valid": bool(record["point_valid"] and record["diagnostics"]["strict_effective_count_pass"]),
                        "minimum_effective_count": STRICT_MIN_EFFECTIVE_COUNT,
                        "blocking_reasons": sorted(set(record["blocking_reasons"] + ([] if record["diagnostics"]["strict_effective_count_pass"] else ["minimum_effective_count_below_5"])))}
    }
    return record


def select_grid(records, *, criterion="bic", policy=POLICY):
    """Select only from a complete valid K1..6 grid; retain missing/invalid K."""
    if criterion not in ("bic", "icl") or policy not in (POLICY, STRICT_POLICY):
        raise ValueError("Unknown criterion or policy")
    rows = {}
    for row in records:
        K = row.get("K")
        start_budget(K)
        if K in rows:
            raise ValueError("Duplicate K in selection grid")
        rows[K] = row
    unresolved = []
    for K in range(1, 7):
        row = rows.get(K)
        valid = row is not None and row.get("policy_sensitivity", {}).get(policy, {}).get("point_valid", False)
        if not valid or not _finite(row.get(criterion)):
            unresolved.append(K)
    answer = {"criterion": criterion, "policy": policy, "expected_K": list(range(1, 7)),
              "observed_K": sorted(rows), "unresolved_K": unresolved,
              "complete_grid": not unresolved, "selected_K": None, "tied_K": [],
              "reason": "incomplete_or_invalid_grid" if unresolved else "ok",
              "boundary_K6_selected": False}
    if unresolved:
        return answer
    minimum = min(row[criterion] for row in rows.values())
    ties = sorted(K for K, row in rows.items() if row[criterion] <= minimum+_roundoff(minimum))
    selected = ties[0]
    answer.update(selected_K=selected, tied_K=ties, selected_criterion=float(rows[selected][criterion]),
                  tie_rule="Smallest K among criteria within max(1e-8,64ULP) of the minimum",
                  boundary_K6_selected=selected == 6)
    return answer
