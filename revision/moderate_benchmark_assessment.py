"""Prespecified, paired assessment of moderate-benchmark saved estimates.

Native comparator algorithms are never refitted or altered here. An unavailable
native interval is not scored as zero coverage. Common likelihood intervals at
Compositional estimates are explicitly external evaluator results.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import copy

import numpy as np

from .benchmark_core import METHODS, MIXTURES, select_grid
from .benchmark_inference import parameter_inference
from .comparison_estimation import (DENSITY_METHODS, DMM_METHODS, dmm_log_density,
    finite_dmm, interval_summary, mcse, point_metrics, point_summary, simplex_gmm_log_density)
from .moderate_benchmark_design import DENSITY_NAMESPACE, seed
from .regular_local_selection import POLICY_NAME, reassess_candidate
from .finite_interior_selection_v2 import (POLICY_NAME as POLICY_V2,
                                         reassess_candidate as reassess_v2)


STRICT_POLICY = "strict-complete-grid-v2"
POLICIES = (STRICT_POLICY, POLICY_NAME, POLICY_V2)


def apply_selection_policy(X, record, policy):
    """Retain raw candidates and strict output; add an explicitly named policy."""
    if policy not in POLICIES:
        raise ValueError("Unknown frozen selection policy")
    strict = copy.deepcopy(record["selection"])
    diagnostics, selections = [], {STRICT_POLICY: strict}
    for name, assessor in ((POLICY_NAME, reassess_candidate), (POLICY_V2, reassess_v2)):
        evaluated = []
        for row in record["candidates"]:
            candidate = dict(row)
            if row["method"] in ("dmm", "compositional"):
                assessment = assessor(X, row)
                diagnostics.append({"method": row["method"], **assessment})
                candidate["point_valid"] = assessment["finite_interior_policy_valid"]
            evaluated.append(candidate)
        selected = {}
        for method in METHODS:
            rows = [row for row in evaluated if row["method"] == method]
            selected[method] = ([select_grid(rows, range(1, 7), criterion)
                                 for criterion in ("bic", "icl")] if method in MIXTURES else
                                [select_grid(rows, range(2, 7), "silhouette")])
        selections[name] = selected
    record["selection_policy"] = policy
    record["selection_by_policy"] = selections
    record["selection_policy_diagnostics"] = diagnostics
    record["selection"] = copy.deepcopy(record["selection_by_policy"][policy])
    return record


def add_comparator_intervals(X, record):
    task = record["task"]
    row = next((r for r in record["candidates"]
                if r["method"] == "compositional" and r["K"] == task["K"]), {})
    try:
        result = parameter_inference(X, row, task["pi"], task["alpha"])
    except (ValueError, KeyError, np.linalg.LinAlgError, FloatingPointError) as exc:
        result = {"valid_point_estimate": False, "error": f"{type(exc).__name__}: {exc}"}
    record["comparator_inference"] = {"compositional": {
        "provenance": "External common Louis/OPG evaluator at unchanged native estimates; not native package intervals",
        "known_K": result}}
    return record


def common_test_sample(task, size=20000):
    if size != 20000:
        raise ValueError("Frozen density assessment uses 20,000 common test draws per cell")
    test_seed = seed(DENSITY_NAMESPACE, task["profile"], task["cell"], 0)
    rng = np.random.default_rng(test_seed)
    pi, alpha = np.asarray(task["pi"]), np.asarray(task["alpha"])
    labels = rng.choice(len(pi), size=size, p=pi)
    X = np.empty((size, task["p"]))
    for k in range(len(pi)):
        X[labels == k] = rng.dirichlet(alpha[k], size=int(np.sum(labels == k)))
    if not np.isfinite(X).all() or np.any(X <= 0):
        raise ValueError("Density test sample is nonfinite or contains zeros; no clipping allowed")
    return X, test_seed


def assess_saved(records, tasks):
    """Use all saved known-K outputs; failures retain their planned denominators."""
    tasks_by_id = {task["id"]: task for task in tasks}
    if len(tasks_by_id) != len(tasks):
        raise ValueError("Duplicate planned task identifiers")
    planned = Counter(task["cell"] for task in tasks)
    cells = {task["cell"]: task for task in tasks}
    test, metadata = {}, []
    for cell, task in cells.items():
        X, test_seed = common_test_sample(task)
        logx = np.log(X)
        from .benchmark_design import sample_hash
        test[cell] = (logx, dmm_log_density(logx, task["pi"], task["alpha"]))
        metadata.append({"cell": cell, "size": len(X), "seed": test_seed,
                         "sha256": sample_hash(X), "shared_across_methods_and_replicates": True})
    points, densities, intervals, statuses, paired = (defaultdict(list) for _ in range(5))
    summed_loss, summed_difference = {}, {}
    seen = set()
    for record in records:
        task = record["task"]
        if task != tasks_by_id.get(task["id"]) or task["id"] in seen:
            raise ValueError("Saved task differs from frozen plan, or is duplicated")
        seen.add(task["id"])
        cell, K, p = task["cell"], task["K"], task["p"]
        pi, alpha = np.asarray(task["pi"]), np.asarray(task["alpha"])
        rows = {row["method"]: row for row in record.get("candidates", []) + record.get("legacy", [])
                if row["K"] == K}
        logx, truth_log_density = test[cell]
        record_loss, record_points = {}, {}
        for method in DENSITY_METHODS:
            row = rows.get(method, {})
            flags = {"id": task["id"], "saved_point_valid": bool(row.get("point_valid")),
                     "native_converged": row.get("native", {}).get("native_converged"),
                     "likelihood_stationary": row.get("diagnostics", row.get("likelihood_diagnostics", {})).get("point_valid")}
            try:
                if method in DMM_METHODS:
                    if not finite_dmm(row, K, p):
                        raise ValueError("Finite native DMM parameters unavailable")
                    point = point_metrics(row, pi, alpha)
                    points[cell, method].append(point)
                    record_points[method] = point
                    predicted = dmm_log_density(logx, row["pi"], row["alpha"])
                else:
                    predicted = simplex_gmm_log_density(logx, row, method.split("_")[1])
                loss = truth_log_density - predicted
                if not np.isfinite(loss).all():
                    raise ValueError("Nonfinite density loss")
                densities[cell, method].append({"KL": float(loss.mean()), "test_MCSE": mcse(loss)})
                summed_loss.setdefault((cell, method), np.zeros(len(loss)))[:] += loss
                record_loss[method] = loss
            except (KeyError, TypeError, ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                flags["error"] = f"{type(exc).__name__}: {exc}"
            statuses[cell, method].append(flags)
        for method, loss in record_loss.items():
            if method == "dmm" or "dmm" not in record_loss:
                continue
            difference = record_loss["dmm"] - loss
            row = {"id": task["id"], "DMM_minus_comparator_KL": float(difference.mean())}
            if method in record_points and "dmm" in record_points:
                a, b = record_points["dmm"], record_points[method]
                for kind in ("pi", "alpha", "mu", "tau"):
                    mask = np.asarray(a["kinds"]) == kind
                    first = np.asarray(a["estimate"])[mask] - np.asarray(a["truth"])[mask]
                    second = np.asarray(b["estimate"])[mask] - np.asarray(b["truth"])[mask]
                    row[f"DMM_minus_comparator_{kind}_MSE"] = float(np.mean(first**2) - np.mean(second**2))
            paired[cell, method].append(row)
            summed_difference.setdefault((cell, method), np.zeros(len(loss)))[:] += difference
        for method in ("dmm", "compositional"):
            known = (record.get("inference", {}).get("known_K", {}) if method == "dmm" else
                     record.get("comparator_inference", {}).get(method, {}).get("known_K", {}))
            for information in ("Louis", "OPG"):
                intervals[cell, method, information].append(known.get("by_information", {}).get(
                    information, {"valid_inference": False, "error": known.get("error", "Interval unavailable")}))
    summaries = []
    for (cell, method), items in sorted(statuses.items()):
        ds = densities[cell, method]
        row = {"cell": cell, "method": method, "planned": planned[cell], "attempted": len(items),
               "not_attempted": planned[cell] - len(items), "finite_density": len(ds),
               "saved_point_valid": sum(item["saved_point_valid"] for item in items),
               "likelihood_stationary": sum(item["likelihood_stationary"] is True for item in items),
               "native_converged_true": sum(item["native_converged"] is True for item in items),
               "failure_reasons": dict(Counter(item["error"] for item in items if "error" in item))}
        if points[cell, method]:
            row.update(point_summary(points[cell, method]))
        if ds:
            row.update(mixture_KL_mean=float(np.mean([item["KL"] for item in ds])),
                       mixture_KL_training_MCSE_conditional_on_test=mcse([item["KL"] for item in ds]),
                       mixture_KL_common_test_integration_MCSE=mcse(summed_loss[cell, method] / len(ds)))
        summaries.append(row)
    paired_summaries = []
    for (cell, method), items in sorted(paired.items()):
        row = {"cell": cell, "comparator": method, "paired_valid": len(items),
               "planned": planned[cell], "negative_difference_favours": "dmm", "metrics": {}}
        for metric in (key for key in items[0] if key != "id"):
            values = [item[metric] for item in items if metric in item]
            average, error = float(np.mean(values)), mcse(values)
            row["metrics"][metric] = {"mean": average, "MCSE": error,
                "paired_valid": len(values), "normal_95_MC_interval":
                None if error is None else [average - 1.959963984540054*error, average + 1.959963984540054*error]}
        row["common_test_KL_integration_MCSE"] = mcse(summed_difference[cell, method] / len(items))
        paired_summaries.append(row)
    return {"scope": "Known-K estimation and density; no post-selection coverage claim",
            "density_test_data": metadata, "parameter_and_density_summary": summaries,
            "paired_comparisons": paired_summaries,
            "interval_summary": [{"cell": cell, "method": method, "information": information,
                "planned": planned[cell], "provenance": "common external likelihood evaluator; native algorithms unchanged",
                **interval_summary(items, len(items))} for (cell, method, information), items in sorted(intervals.items())],
            "native_interval_availability": {method: "Not supplied by this adapter; no native-coverage comparison"
                for method in DMM_METHODS if method not in ("dmm", "compositional")}}
