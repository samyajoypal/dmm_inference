"""Add OPG uncertainty to saved, hash-verified fits without refitting.

Pure replay and summary functions used by the portable study commands.
Numerical calculations match the saved-fit assessment used in the study.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .archive_impact import historical_sample
from .campaign_summary import summarise_estimation
from .campaign_worker import estimate_record
from .likelihood import log_likelihood
from .opg import information_diagnostics, observation_scores


LIKELIHOOD_TOLERANCE = 1e-7
SE_REPLAY_TOLERANCE = 1e-12


def _fit_from_record(record, information):
    saved = record["full"]
    return SimpleNamespace(
        pi=np.asarray(saved["pi"], dtype=float),
        alpha=np.asarray(saved["alpha"], dtype=float),
        information=np.asarray(information, dtype=float),
        success=bool(saved["success"]),
        start_records=saved["start_records"],
        log_likelihood=float(saved["log_likelihood"]),
    )


def _check_same_estimate(left, right):
    for key in ("names", "kinds", "alignment_permutation", "truth", "estimate"):
        if not np.array_equal(np.asarray(left[key]), np.asarray(right[key])):
            raise ValueError(f"Saved and replayed {key} do not match exactly")
    if left["valid_point_estimate"] != right["valid_point_estimate"]:
        raise ValueError("Point-estimate validity changed during no-refit replay")


def replay_record(record):
    """Verify one saved sample/fit, then evaluate OPG at unchanged estimates."""
    task = record["task"]
    if task["kind"] not in ("estimation", "consistency"):
        raise ValueError("Only main/consistency estimation records are permitted")
    pi_true = np.asarray(task["pi"], dtype=float)
    alpha_true = np.asarray(task["alpha"], dtype=float)
    X = historical_sample(task["n"], pi_true, alpha_true, task["data_seed"])
    sample_hash = hashlib.sha256(X.astype("<f8").tobytes(order="C")).hexdigest()
    if sample_hash != record["data_sha256"]:
        raise ValueError(f"Sample SHA256 mismatch for task {task['id']}")
    full = record["full"]
    pi, alpha = np.asarray(full["pi"]), np.asarray(full["alpha"])
    likelihood = log_likelihood(X, pi, alpha)
    difference = float(likelihood - full["log_likelihood"])
    if abs(difference) > LIKELIHOOD_TOLERANCE:
        raise ValueError(f"Saved likelihood mismatch for task {task['id']}: {difference}")

    # Audit existing marginal transformations before adding the second method.
    louis_replay = estimate_record(_fit_from_record(record, full["information"]),
                                   pi_true, alpha_true)
    saved = record["estimates"]
    _check_same_estimate(saved, louis_replay)
    for flag in ("valid_inference", "valid_transformed_intervals"):
        if saved[flag] != louis_replay[flag]:
            raise ValueError(f"Louis {flag} changed for task {task['id']}")
    replay_differences = {}
    for key in ("se", "raw_lower", "raw_upper", "transformed_lower", "transformed_upper"):
        if saved[key] is not None:
            delta = np.abs(np.asarray(saved[key]) - np.asarray(louis_replay[key]))
            replay_differences[key] = float(delta.max())
            if not np.all(delta <= SE_REPLAY_TOLERANCE):
                raise ValueError(f"Louis {key} replay differs for task {task['id']}")

    scores = observation_scores(X, pi, alpha)
    diagnostics = information_diagnostics(scores)
    score_difference = float(np.max(np.abs(scores.sum(axis=0) - np.asarray(full["score"]))))
    if score_difference > 1e-7:
        raise ValueError(f"Saved total score mismatch for task {task['id']}: {score_difference}")
    information = scores.T @ scores
    opg = estimate_record(_fit_from_record(record, information), pi_true, alpha_true)
    _check_same_estimate(saved, opg)
    if not diagnostics["full_column_rank"]:
        # A rounded singular Gram matrix can occasionally pass Cholesky. Rank
        # deficiency must still be an explicit inference failure.
        opg.update({"valid_inference": False, "valid_transformed_intervals": False,
                    "se": None, "raw_lower": None, "raw_upper": None,
                    "transformed_lower": None, "transformed_upper": None,
                    "inference_error": "OPG observation-score matrix is rank deficient"})
    return {"task": copy.deepcopy(task), "data_sha256": sample_hash,
            "refitted": False, "verification": {
                "sample_sha256_matches": True, "log_likelihood_difference": difference,
                "louis_replay_max_abs_difference": replay_differences,
                "total_score_max_abs_difference": score_difference,
                "point_estimates_unchanged": True},
            "opg_diagnostics": diagnostics,
            "louis": copy.deepcopy(saved), "opg": opg}


def summarise_records(records):
    groups = defaultdict(list)
    for record in records:
        task = record["task"]
        groups[(task["kind"], task["scenario"], task["n"], task["K"], task["p"])].append(record)
    cells = []
    for (kind, scenario, n, K, p), rows in sorted(groups.items()):
        methods = {}
        for method in ("louis", "opg"):
            methods[method] = summarise_estimation(
                [{"task": row["task"], "estimates": row[method]} for row in rows])
            for parameter in methods[method]["parameters"]:
                emp_sd, se = parameter["emp_se"], parameter["mean_se"]
                parameter["mean_se_over_empirical_sd"] = (
                    se / emp_sd if se is not None and emp_sd is not None and emp_sd > 0 else None)
        # This is an invariant, not a performance-based acceptance criterion.
        for louis, opg in zip(methods["louis"]["parameters"], methods["opg"]["parameters"]):
            for key in ("true", "mean", "bias", "rmse", "emp_se", "estimate_valid"):
                if louis[key] != opg[key]:
                    raise ValueError(f"No-refit point-summary invariant failed: {key}")
        cells.append({"kind": kind, "scenario": scenario, "n": n, "K": K, "p": p,
                      "attempted": len(rows), "methods": methods})
    return {"datasets": len(records), "refits": 0, "new_datasets": 0,
            "all_samples_sha256_verified": all(row["verification"]["sample_sha256_matches"] for row in records),
            "all_point_estimates_unchanged": all(row["verification"]["point_estimates_unchanged"] for row in records),
            "maximum_abs_likelihood_difference": max(abs(row["verification"]["log_likelihood_difference"]) for row in records),
            "valid_louis_inference": sum(row["louis"]["valid_inference"] for row in records),
            "valid_opg_inference": sum(row["opg"]["valid_inference"] for row in records),
            "rank_deficient_opg": sum(not row["opg_diagnostics"]["full_column_rank"] for row in records),
            "opg_failure_reasons": dict(Counter(row["opg"].get("inference_error", "unspecified")
                                            for row in records if not row["opg"]["valid_inference"])),
            "cells": cells,
            "interpretation": ["The two mean model SEs use Louis and uncentred observation-score OPG information at identical saved estimates.",
                               "Empirical SD across repetitions is a separate reference, not a third information estimator.",
                               "Raw and marginal log/logit intervals are separate; neither is a joint simplex region.",
                               "R=100 near95% coverage implies Monte Carlo SE about2.18 percentage points; report Wilson intervals and valid denominators."]}


def write_summary_csv(path, summary):
    rows = []
    for cell in summary["cells"]:
        metadata = {key: cell[key] for key in ("kind", "scenario", "n", "K", "p")}
        for method, values in cell["methods"].items():
            for parameter in values["parameters"]:
                row = {**metadata, "information_method": method}
                row.update({key: parameter[key] for key in (
                    "parameter", "parameter_kind", "true", "attempted", "estimate_valid",
                    "estimate_invalid", "se_valid", "mean", "bias", "rmse", "emp_se",
                    "mean_se", "mean_se_over_empirical_sd")})
                for prefix in ("raw", "transformed"):
                    interval = parameter[f"{prefix}_interval"]
                    row.update({f"{prefix}_{key}": interval[key]
                                for key in ("valid", "covered", "cover", "mean_ci_len")})
                    for key, bounds in (("wilson_95", interval["wilson_95"]),
                                        ("all_attempts_bounds", interval["all_attempts_bounds"])):
                        row[f"{prefix}_{key}_lower"] = bounds[0] if bounds else None
                        row[f"{prefix}_{key}_upper"] = bounds[1] if bounds else None
                rows.append(row)
    with Path(path).open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
