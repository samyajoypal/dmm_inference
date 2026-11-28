"""One bounded simulation task, retaining historical EM and corrected inference.

The generating parameters are used for sampling and post-fit evaluation only.
Historical EM is a recorded baseline and a data-derived optimisation start, not
a source of constrained estimates or a substitute for numerical diagnostics.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, replace

import numpy as np
from scipy.stats import norm

from .archive_impact import alignment, historical_sample, parameter_vectors
from .em_bridge import fit_historical_meanprecision
from .fitting import align_full_to_null, fit_reference
from .hypotheses import linear_constraint
from .inference import (covariance_from_information, delta_wald_test,
                        mixing_weight_covariance, positive_wald_interval,
                        probability_wald_interval, score_test, wald_test)
from .likelihood import validate_parameters
from .run_calibration import (HIGHER_LIKELIHOOD_TOLERANCE, TESTS,
                              _evaluate_tests, _fit_record, _invalid)


def _usable(fit):
    return bool(fit.success and not any(
        not row["success"] and row["log_likelihood"] >
        fit.log_likelihood + HIGHER_LIKELIHOOD_TOLERANCE
        for row in fit.start_records
    ))


def _validate_task(task):
    for name, low, high in (("n", 1, 10000), ("K", 2, 5), ("p", 2, 20)):
        value = task[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not low <= value <= high:
            raise ValueError(f"Campaign {name} must be an integer in [{low},{high}].")
    if task["kind"] not in ("estimation", "consistency", "size", "power", "curve"):
        raise ValueError("Unsupported campaign task kind.")
    pi, alpha = validate_parameters(task["pi"], task["alpha"])
    if alpha.shape != (task["K"], task["p"]):
        raise ValueError("Task DGP dimensions do not agree with K and p.")
    if task["kind"] in ("size", "power", "curve"):
        linear_constraint(task["K"], task["p"], task["hypothesis"], task["component"])
    return pi, alpha


def _settings(settings):
    result = {"n_starts": 5, "max_iter": 1000, "gradient_tolerance": 1e-5,
              "em_max_iter": 200, "em_tol": 1e-6, "em_timeout_seconds": 120.0}
    result.update({key: value for key, value in settings.items() if key in result})
    if (isinstance(result["n_starts"], bool) or not isinstance(result["n_starts"], (int, np.integer))
            or not 5 <= result["n_starts"] <= 10):
        raise ValueError("Campaign n_starts must be between 5 and 10.")
    if (isinstance(result["max_iter"], bool) or not isinstance(result["max_iter"], (int, np.integer))
            or not 1 <= result["max_iter"] <= 5000):
        raise ValueError("Campaign max_iter must be between 1 and 5000.")
    for key in ("gradient_tolerance", "em_tol", "em_timeout_seconds"):
        if not np.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f"{key} must be positive and finite.")
    return result


def combine_full_fits(candidates):
    """Choose a validated candidate while retaining every completed start."""
    if not candidates:
        raise ValueError("No unrestricted fit was returned.")
    selected_stage, selected = max(candidates, key=lambda item: (item[1].success, item[1].log_likelihood))
    starts = []
    for stage, fit in candidates:
        for original in fit.start_records:
            starts.append({**original, "original_start": original["start"],
                           "start": len(starts), "search_stage": stage})
    return replace(selected, start_records=starts), selected_stage


def _guard_against_higher_em(full, legacy):
    """A lower unrestricted solution cannot supersede a better recorded baseline."""
    diagnostics = {"checked": False, "selected_fit_numerical_success": bool(full.success),
                   "invalidated": False}
    if legacy.get("status") != "completed":
        return full, diagnostics
    value = legacy.get("log_likelihood")
    if value is None or not np.isfinite(value):
        diagnostics["reason"] = "Historical EM likelihood is unavailable or nonfinite."
        return full, diagnostics
    excess = float(value-full.log_likelihood)
    diagnostics.update({"checked": True, "historical_em_likelihood_excess": excess,
                        "absolute_tolerance": HIGHER_LIKELIHOOD_TOLERANCE})
    if excess > HIGHER_LIKELIHOOD_TOLERANCE:
        diagnostics["invalidated"] = True
        full = replace(full, success=False,
                       diagnostic_reason="historical_em_likelihood_exceeds_selected_fit")
    return full, diagnostics


def estimate_record(fit, true_pi, true_alpha):
    """Align only after fitting; transform covariance before relabelling weights."""
    permutation = alignment(fit.alpha, true_alpha)
    pi, alpha = fit.pi[permutation], fit.alpha[permutation]
    names, kinds, truth = parameter_vectors(true_pi, true_alpha)
    _, _, estimate = parameter_vectors(pi, alpha)
    result = {"names": names, "kinds": kinds, "truth": truth, "estimate": estimate,
              "alignment_permutation": permutation, "valid_point_estimate": _usable(fit),
              "valid_inference": False, "se": None, "raw_lower": None, "raw_upper": None,
              "valid_transformed_intervals": False,
              "transformed_lower": None, "transformed_upper": None}
    if not _usable(fit):
        result["inference_error"] = "Selected full fit failed diagnostics or has an unresolved higher-likelihood start."
        return result
    try:
        covariance = covariance_from_information(fit.information)
        K, p = alpha.shape
        cov_pi = mixing_weight_covariance(fit.pi, covariance, permutation)
        indices = np.concatenate([np.arange(k*p, (k+1)*p) for k in permutation])
        cov_alpha = covariance[K-1:, K-1:][np.ix_(indices, indices)]
        tau = alpha.sum(axis=1)
        mu = alpha / tau[:, None]
        jacobian = np.zeros((K*p + K, K*p))
        for k in range(K):
            block = slice(k*p, (k+1)*p)
            jacobian[block, block] = (np.eye(p) - mu[k, :, None]) / tau[k]
            jacobian[K*p+k, block] = 1.0
        variances = np.r_[np.diag(cov_pi), np.diag(cov_alpha),
                          np.diag(jacobian @ cov_alpha @ jacobian.T)]
        if not np.all(np.isfinite(variances)) or np.any(variances <= 0):
            raise ValueError("Nonpositive or nonfinite marginal variance.")
        se = np.sqrt(variances)
        half_width = norm.ppf(.975) * se
        result.update({"valid_inference": True, "se": se,
                       "raw_lower": estimate-half_width, "raw_upper": estimate+half_width})
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        result["inference_error"] = f"{type(exc).__name__}: {exc}"
        return result
    try:
        lower, upper = np.empty_like(estimate), np.empty_like(estimate)
        for j, kind in enumerate(kinds):
            interval = probability_wald_interval if kind in ("pi", "mu") else positive_wald_interval
            lower[j], upper[j] = interval(estimate[j], se[j])
        result.update({"valid_transformed_intervals": True,
                       "transformed_lower": lower, "transformed_upper": upper})
    except (ValueError, FloatingPointError) as exc:
        result["transformed_error"] = f"{type(exc).__name__}: {exc}"
    return result


def raw_weight_wald(full):
    """Historical T2 estimand pi[j]-pi[0], with an exact full-coordinate delta."""
    if not _usable(full):
        return _invalid("full_fit_failed_or_unresolved", full.diagnostic_reason)
    try:
        pi = full.pi
        K, p = full.alpha.shape
        weight_jacobian = -pi[:, None] * pi[None, :-1]
        weight_jacobian[:K-1] += np.diag(pi[:-1])
        constraint_jacobian = np.zeros((K-1, K-1+K*p))
        constraint_jacobian[:, :K-1] = weight_jacobian[1:] - weight_jacobian[0]
        result = delta_wald_test(pi[1:] - pi[0], covariance_from_information(full.information),
                                 constraint_jacobian)
        return {"valid": True, **asdict(result), "parameterisation": "raw_weight_differences"}
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        return _invalid("test_numerical_validation_failed", f"{type(exc).__name__}: {exc}")


def _tests_with_missing_null(full, constraint, hypothesis):
    results = {name: _invalid("null_fit_unavailable") for name in TESTS}
    if hypothesis not in ("T1", "T2"):
        return results
    if not _usable(full):
        results["wald"] = _invalid("full_fit_failed_or_unresolved", full.diagnostic_reason)
        return results
    try:
        result = wald_test(full.theta, covariance_from_information(full.information),
                           constraint.matrix, constraint.target)
        results["wald"] = {"valid": True, **asdict(result)}
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        results["wald"] = _invalid("test_numerical_validation_failed", f"{type(exc).__name__}: {exc}")
    return results


def _tests_with_missing_full(null, constraint):
    results = {name: _invalid("full_fit_unavailable") for name in TESTS}
    if not _usable(null):
        results["score"] = _invalid("null_fit_failed_or_unresolved", null.diagnostic_reason)
        return results
    if np.max(np.abs(constraint.residual(null.theta))) > 1e-8:
        results["score"] = _invalid("null_constraint_violation")
        return results
    try:
        result = score_test(null.score, null.information, constraint.matrix)
        results["score"] = {"valid": True, **asdict(result)}
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        results["score"] = _invalid("test_numerical_validation_failed", f"{type(exc).__name__}: {exc}")
    return results


def execute_task(task: dict, settings: dict) -> dict:
    """Return one serialisable record; failures never overwrite historical files."""
    started = time.perf_counter()
    record = {**task, "task": dict(task), "status": "failed", "errors": [], "tests": {}}
    is_test = task.get("kind") in ("size", "power", "curve")
    if is_test:
        record["tests"] = {name: _invalid("task_not_completed") for name in TESTS}
    try:
        true_pi, true_alpha = _validate_task(task)
        options = _settings(settings)
        record["settings"] = options
        record["diagnostic_only"] = bool(np.min(true_pi) < 1e-4)
        if record["diagnostic_only"]:
            record["regularity_warning"] = "A generating mixture weight is below 1e-4; these results are diagnostic, not regular calibration evidence."
        X = historical_sample(task["n"], true_pi, true_alpha, task["data_seed"])
        record["data_sha256"] = hashlib.sha256(X.astype("<f8").tobytes(order="C")).hexdigest()
        try:
            legacy = fit_historical_meanprecision(
                X, task["K"], seed=task["fit_seed"], max_iter=options["em_max_iter"],
                tol=options["em_tol"], timeout_seconds=options["em_timeout_seconds"],
                gradient_tolerance=options["gradient_tolerance"])
        except Exception as exc:
            legacy = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        record["legacy_fit"] = legacy
        initial = None
        if legacy.get("status") == "completed":
            try:
                initial = validate_parameters(legacy["pi"], legacy["alpha"])
                if initial[1].shape != true_alpha.shape:
                    raise ValueError("EM parameters have unexpected shape.")
                perm = alignment(initial[1], true_alpha)
                legacy["alignment_permutation"] = perm
                legacy["aligned_estimate"] = parameter_vectors(initial[0][perm], initial[1][perm])[2]
            except (ValueError, KeyError) as exc:
                initial = None
                legacy["initialisation_error"] = str(exc)
        seeds = np.random.SeedSequence(task["fit_seed"]).generate_state(4)
        candidates = []

        def search(stage, *, hypothesis="unrestricted", supplied=None, n_starts=None, seed_index=0):
            try:
                return fit_reference(X, task["K"], hypothesis=hypothesis,
                    component=task.get("component", 0) or 0, initial=supplied,
                    seed=int(seeds[seed_index]), n_starts=n_starts or options["n_starts"],
                    max_iter=options["max_iter"], gradient_tolerance=options["gradient_tolerance"])
            except Exception as exc:
                record["errors"].append({"stage": stage, "error": f"{type(exc).__name__}: {exc}"})
                return None

        full = search("full_initial", supplied=initial)
        if full is None and initial is not None:
            full = search("full_data_only_fallback", seed_index=3)
        if full is not None:
            candidates.append(("initial_search", full))
        null = None
        if is_test:
            supplied = (full.pi, full.alpha) if full is not None and _usable(full) else None
            null = search("null", hypothesis=task["hypothesis"], supplied=supplied, seed_index=1)
            if null is not None:
                record["null"] = _fit_record(null)
                warm = search("full_null_warm_start", supplied=(null.pi, null.alpha), n_starts=1, seed_index=2)
                if warm is not None:
                    candidates.append(("null_warm_start", warm))
        if not candidates and null is not None:
            constraint = linear_constraint(task["K"], task["p"], task["hypothesis"], task["component"])
            record["tests"] = _tests_with_missing_full(null, constraint)
            for result in record["tests"].values():
                result["diagnostic_only"] = record["diagnostic_only"]
            record["status"] = "completed"
            record["elapsed_seconds"] = time.perf_counter()-started
            return record
        full, selected_stage = combine_full_fits(candidates)
        if null is not None:
            full = align_full_to_null(X, full, null, gradient_tolerance=options["gradient_tolerance"])
        full, em_guard = _guard_against_higher_em(full, legacy)
        record["full"] = {**_fit_record(full), "selected_search": selected_stage}
        record["full"]["historical_em_comparison_guard"] = em_guard
        record["estimates"] = estimate_record(full, true_pi, true_alpha)
        if "aligned_estimate" in legacy:
            delta = record["estimates"]["estimate"] - legacy["aligned_estimate"]
            record["legacy_comparison"] = {"aligned_estimate_difference": delta,
                "max_absolute_parameter_difference": float(np.max(np.abs(delta))),
                "log_likelihood_difference": float(full.log_likelihood-legacy["log_likelihood"])}
        if is_test:
            constraint = linear_constraint(task["K"], task["p"], task["hypothesis"], task["component"])
            record["tests"] = (_evaluate_tests(null, full, constraint, task["hypothesis"])
                               if null is not None else _tests_with_missing_null(full, constraint, task["hypothesis"]))
            if task["hypothesis"] == "T2":
                record["tests_sensitivity"] = {"wald_alr": record["tests"]["wald"]}
                record["tests"]["wald"] = raw_weight_wald(full)
            for result in record["tests"].values():
                result["diagnostic_only"] = record["diagnostic_only"]
        record["status"] = "completed"
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["errors"].append({"stage": "task", "error": record["error"]})
        if is_test:
            for name, result in record["tests"].items():
                if result.get("reason") == "task_not_completed":
                    record["tests"][name] = _invalid("task_exception", record["errors"][-1]["error"])
    record["elapsed_seconds"] = time.perf_counter()-started
    return record
