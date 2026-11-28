"""Summaries and descriptive archive comparisons for the full revision campaign.

The original outputs are read-only. Point estimates, intervals and individual
tests have separate denominators. A changed data-generating model is never
presented as a numerical correction of an old result.
"""

from __future__ import annotations

import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from sim_dmm.scenarios import make_scenarios
from .archive_impact import parameter_vectors
from .records import write_json
from .run_calibration import LEVELS, TESTS, summarise_cell, wilson_interval


CELL_FIELDS = ("kind", "scenario", "n", "K", "p", "hypothesis", "component", "effect", "design")
LEGACY_NAMES = {"T1": "T1_identical_precision", "T2": "T2_identical_pi",
                "T3": "T3_uniform_alpha_comp0", "T4": "T4_fixed_alpha1_all1"}


def _metadata(task):
    result = {key: task.get(key) for key in CELL_FIELDS}
    result.update({key: task[key] for key in ("pi", "alpha") if key in task})
    return result


def _values(estimates, name, length):
    value = estimates.get(name)
    if value is None:
        return np.full(length, np.nan)
    value = np.asarray(value, dtype=float)
    if value.shape != (length,):
        raise ValueError(f"{name} must contain one value per named parameter")
    return value


def _parameter_spec(records):
    for record in records:
        estimates = record.get("estimates") or {}
        if "names" in estimates:
            names, kinds = list(estimates["names"]), list(estimates["kinds"])
            truth = np.asarray(estimates["truth"], dtype=float)
            if (not names or len(set(names)) != len(names) or len(kinds) != len(names)
                    or truth.shape != (len(names),) or not np.all(np.isfinite(truth))):
                raise ValueError("Invalid parameter names, kinds or truth")
            return names, kinds, truth
    task = records[0]["task"]
    if "pi" not in task or "alpha" not in task:
        raise ValueError("All estimates failed and no generating parameters were recorded")
    return parameter_vectors(np.asarray(task["pi"], dtype=float),
                             np.asarray(task["alpha"], dtype=float))


def _coverage_stats(lower, upper, valid, truth, attempted):
    count = int(np.count_nonzero(valid))
    covered = int(np.count_nonzero((lower <= truth) & (truth <= upper) & valid))
    return {"valid": count, "covered": covered, "cover": covered / count if count else None,
            "mean_ci_len": float(np.mean((upper - lower)[valid])) if count else None,
            "wilson_95": wilson_interval(covered, count),
            "all_attempts_bounds": [covered / attempted, (covered + attempted - count) / attempted]}


def summarise_estimation(records):
    """Summarise point estimates independently of covariance/interval failures."""
    if not records:
        raise ValueError("Cannot summarise an empty estimation cell")
    names, kinds, truth = _parameter_spec(records)
    columns = {key: [] for key in ("estimate", "se", "raw_lower", "raw_upper",
                                    "transformed_lower", "transformed_upper", "legacy_estimate")}
    failures = Counter()
    for record in records:
        estimates = record.get("estimates") or {}
        if "names" in estimates:
            if (list(estimates["names"]) != names or list(estimates["kinds"]) != kinds
                    or not np.array_equal(np.asarray(estimates["truth"], dtype=float), truth)):
                raise ValueError("Parameter definitions differ within one simulation cell")
        errors = [estimates.get(key) for key in ("error", "failure_reason", "inference_error", "transformed_error")]
        errors += [record.get("error"), record.get("exception")]
        for error in set(str(value) for value in errors if value):
            failures[error] += 1
        if not any(errors) and "estimate" not in estimates:
            failures["missing_estimates"] += 1
        for key in columns:
            if key == "legacy_estimate":
                values = _values(record.get("legacy_fit") or {}, "aligned_estimate", len(names))
            else:
                values = _values(estimates, key, len(names))
                permitted = estimates.get("valid_point_estimate", True)
                if key in ("se", "raw_lower", "raw_upper"):
                    permitted = permitted and estimates.get("valid_inference", True)
                if key.startswith("transformed_"):
                    permitted = permitted and estimates.get("valid_transformed_intervals", True)
                if not permitted:
                    values = np.full(len(names), np.nan)
            columns[key].append(values)
    columns = {key: np.asarray(values) for key, values in columns.items()}
    rows = []
    attempted = len(records)
    for j, (name, kind, target) in enumerate(zip(names, kinds, truth)):
        estimate, se = columns["estimate"][:, j], columns["se"][:, j]
        valid = np.isfinite(estimate)
        se_valid = valid & np.isfinite(se) & (se >= 0)
        count = int(np.count_nonzero(valid))
        point = estimate[valid]
        row = {"parameter": name, "parameter_kind": kind, "true": float(target),
               "attempted": attempted, "estimate_valid": count,
               "estimate_invalid": attempted-count, "se_valid": int(np.count_nonzero(se_valid)),
               "mean": float(point.mean()) if count else None,
               "bias": float(point.mean()-target) if count else None,
               "rmse": float(np.sqrt(np.mean((point-target)**2))) if count else None,
               "emp_se": float(point.std(ddof=1)) if count > 1 else None,
               "mean_se": float(se[se_valid].mean()) if np.any(se_valid) else None}
        legacy = columns["legacy_estimate"][:, j]
        paired = valid & np.isfinite(legacy)
        difference = estimate[paired] - legacy[paired]
        row.update({"paired_em_reference_valid": int(np.count_nonzero(paired)),
                    "paired_em_reference_mean_difference": float(difference.mean()) if difference.size else None,
                    "paired_em_reference_max_abs_difference": float(np.abs(difference).max()) if difference.size else None,
                    "paired_em_reference_rmse_difference": float(np.sqrt(np.mean(difference**2))) if difference.size else None})
        for prefix in ("raw", "transformed"):
            lower, upper = columns[f"{prefix}_lower"][:, j], columns[f"{prefix}_upper"][:, j]
            interval_valid = valid & np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
            stats = _coverage_stats(lower, upper, interval_valid, target, attempted)
            row[f"{prefix}_interval"] = stats
        rows.append(row)
    return {"attempted": attempted, "failure_reasons": dict(sorted(failures.items())),
            "parameters": rows,
            "interval_interpretation": "Raw symmetric intervals and separate marginal log/logit sensitivity intervals; not joint simplex regions."}


def summarise_campaign(records):
    """Accept an iterable of task records, retaining only summary-relevant data."""
    groups = defaultdict(list)
    identifiers = set()
    for record in records:
        task = record["task"]
        identifier = task["id"]
        if identifier in identifiers:
            raise ValueError(f"Duplicate task id: {identifier}")
        identifiers.add(identifier)
        if task["kind"] not in ("estimation", "consistency", "size", "power", "curve"):
            raise ValueError("Unsupported simulation task kind")
        key = tuple(task.get(name) for name in CELL_FIELDS)
        compact = {name: record[name] for name in ("task", "estimates", "tests", "error", "exception", "errors", "diagnostic_only") if name in record}
        if "legacy_fit" in record:
            compact["legacy_fit"] = {key: record["legacy_fit"].get(key)
                                      for key in ("aligned_estimate", "status", "stationary", "error")}
        for label in ("null", "full"):
            if label in record:
                compact[label] = {key: record[label][key] for key in ("success", "unresolved_higher_likelihood_start")}
        groups[key].append(compact)
    result = {"attempted": len(identifiers), "estimation_cells": [], "test_cells": [],
              "interpretation": ["All attempted tasks are counted, including invalid inference.",
                                  "Conditional rates and uncertainty use the stated valid denominator.",
                                  "Archive differences are descriptive; archived aggregates cannot supply paired Monte Carlo uncertainty."]}
    for key in sorted(groups, key=lambda value: tuple(str(v) for v in value)):
        rows = groups[key]
        task = rows[0]["task"]
        for other in rows[1:]:
            for name in ("pi", "alpha"):
                if name in task and not np.array_equal(np.asarray(task[name]), np.asarray(other["task"].get(name))):
                    raise ValueError("Generating parameters differ within one simulation cell")
        metadata = _metadata(task)
        metadata["diagnostic_only"] = (bool(task.get("regularity_note"))
            or ("pi" in task and bool(np.min(np.asarray(task["pi"], dtype=float)) < 1e-4))
            or any(row.get("diagnostic_only", False) for row in rows))
        recoveries = Counter(f"{item.get('stage', 'unknown')}: {item.get('error', 'unspecified')}"
                             for row in rows for item in row.get("errors", []))
        metadata["recorded_execution_errors_by_stage"] = dict(sorted(recoveries.items()))
        legacy = [row.get("legacy_fit") or {} for row in rows]
        metadata["historical_em"] = {
            "status_counts": dict(Counter(fit.get("status") or "unavailable" for fit in legacy)),
            "stationary": sum(bool(fit.get("stationary")) for fit in legacy),
            "failure_details": dict(Counter(str(fit["error"]) for fit in legacy if fit.get("error")))}
        if task["kind"] in ("estimation", "consistency"):
            result["estimation_cells"].append({**metadata, **summarise_estimation(rows)})
        else:
            normalised = []
            for row in rows:
                tests = row.get("tests") or {}
                normalised.append({**{key: row[key] for key in ("null", "full") if key in row},
                    "tests": {test: tests.get(test, {"valid": False,
                    "reason": "missing_test_result", "detail": row.get("error") or row.get("exception")})
                    for test in TESTS}})
            summary = summarise_cell(normalised)
            for test in TESTS:
                summary["tests"][test]["failure_details"] = dict(Counter(
                    str(row["tests"][test].get("detail") or row["tests"][test]["reason"])
                    for row in normalised if not row["tests"][test]["valid"]))
            result["test_cells"].append({**metadata, **summary})
    return result


def _read_csv(path, input_hashes, project_root):
    if not path.exists():
        return None
    input_hashes[str(path.relative_to(project_root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _same_parameters(cell, pi, alpha):
    try:
        got_pi, got_alpha = np.asarray(cell["pi"], dtype=float), np.asarray(cell["alpha"], dtype=float)
        return (got_pi.shape == pi.shape and got_alpha.shape == alpha.shape
                and np.allclose(got_pi, pi, rtol=0, atol=1e-12)
                and np.allclose(got_alpha, alpha, rtol=0, atol=1e-12))
    except (KeyError, TypeError, ValueError):
        return False


def _legacy_test_parameters(hypothesis, kind, effect):
    scenario = make_scenarios()[0]
    order = np.argsort(-scenario.pi)
    pi, alpha = scenario.pi[order].copy(), scenario.alpha[order].copy()
    if kind == "size":
        if hypothesis == "T1":
            alpha = alpha / alpha.sum(axis=1)[:, None] * alpha.sum(axis=1).mean()
        elif hypothesis == "T2":
            pi[:] = 1 / len(pi)
        elif hypothesis == "T3":
            alpha[0] = alpha[0].sum() / alpha.shape[1]
        elif hypothesis == "T4":
            alpha[1] = 1
    else:
        if hypothesis == "T1":
            alpha[0] *= 1 + effect
        elif hypothesis == "T2":
            pi[:2] += [effect, -effect]
            pi = np.clip(pi, 1e-6, None)
            pi /= pi.sum()
        elif hypothesis == "T3":
            row = np.ones(alpha.shape[1])
            row[:2] = np.exp([effect, -effect])
            alpha[0] = row / row.sum() * alpha[0].sum()
        elif hypothesis == "T4":
            alpha[1] = 1
            alpha[1, :2] = np.exp([effect, -effect])
    return pi, alpha


def _difference_row(cell, parameter, metric, archived, revised, status, note, source):
    if cell.get("diagnostic_only"):
        status = "diagnostic_only"
        note = "Near-boundary historical DGP; regular chi-square interpretation is unsupported. " + note
    comparable = status in ("same_design", "same_design_unpaired_provenance")
    return {**{name: cell.get(name) for name in CELL_FIELDS}, "parameter": parameter,
            "metric": metric, "archived": archived, "revised": revised,
            "difference": float(revised-archived) if comparable and archived is not None and revised is not None else None,
            "comparison_status": status, "note": note, "archive_source": source}


def compare_archives(summary, project_root):
    """Compare only matching DGPs; preserve unresolved provenance explicitly."""
    project_root = Path(project_root).resolve()
    inputs, comparisons = {}, []
    main_path = project_root / "sim_dmm/out/clean/paper_summary_all.csv"
    main = _read_csv(main_path, inputs, project_root)
    main_index = {(int(row["Dataset"]), row["Parameter"]): row for row in main or []}
    consistency_path = project_root / "sim_dmm/out/clean/consistency_rmse_dataset1.csv"
    consistency = _read_csv(consistency_path, inputs, project_root)
    consistency_index = {(int(row["N"]), row["param"]): row for row in consistency or []}
    scenarios = make_scenarios()
    for cell in summary["estimation_cells"]:
        scenario = int(cell["scenario"])
        expected = scenarios[scenario-1]
        matches = (cell["K"] == expected.K and cell["p"] == expected.p
                   and _same_parameters(cell, expected.pi, expected.alpha))
        if cell["kind"] == "estimation":
            matches = matches and cell["n"] == 3000
            status = "same_design_unpaired_provenance" if scenario in (1, 3) else "same_design"
            note = ("S1/S3 archived raw/summary provenance is unresolved; descriptive same-design summary comparison only."
                    if scenario in (1, 3) else "Same documented DGP; realised fit/seed differences require replicate-level review.")
            for row in cell["parameters"]:
                old = main_index.get((scenario, row["parameter"]))
                for metric in ("mean", "bias", "rmse", "mean_se", "emp_se", "mean_ci_len", "cover"):
                    new_value = row["raw_interval"][metric] if metric in ("mean_ci_len", "cover") else row[metric]
                    same_truth = old is None or abs(float(old["true"])-row["true"]) <= 1e-12
                    actual_status = status if matches and same_truth and old else "different_design" if not matches or not same_truth else "archive_missing"
                    comparison = _difference_row(cell, row["parameter"], metric,
                        float(old[metric]) if old else None, new_value, actual_status, note,
                        str(main_path.relative_to(project_root)))
                    valid_count = row["raw_interval"]["valid"] if metric in ("mean_ci_len", "cover") else row["se_valid"] if metric == "mean_se" else row["estimate_valid"]
                    comparison.update({"attempted": cell["attempted"], "valid": valid_count,
                                       "invalid": cell["attempted"]-valid_count})
                    comparisons.append(comparison)
        else:
            matches = matches and scenario == 1 and cell["n"] in (500, 1000, 5000, 10000)
            for row in cell["parameters"]:
                if row["parameter_kind"] not in ("pi", "alpha"):
                    continue
                name = re.sub(r"[$\\{}]", "", row["parameter"])
                old = consistency_index.get((cell["n"], name))
                status = "same_design" if matches and old else "different_design" if not matches else "archive_missing"
                comparison = _difference_row(cell, row["parameter"], "rmse", float(old["rmse"]) if old else None,
                    row["rmse"], status, "Same documented consistency DGP; compare fitted estimates separately.",
                    str(consistency_path.relative_to(project_root)))
                comparison.update({"attempted": cell["attempted"], "valid": row["estimate_valid"],
                                   "invalid": cell["attempted"]-row["estimate_valid"]})
                comparisons.append(comparison)
    for cell in summary["test_cells"]:
        hypothesis, kind = cell["hypothesis"], cell["kind"]
        if hypothesis not in LEGACY_NAMES:
            raise ValueError("Unknown test hypothesis")
        legacy_name = LEGACY_NAMES[hypothesis]
        effect = float(cell["effect"] or 0)
        if kind == "curve":
            path = project_root / f"sim_dmm/out/tests/power_curve_{legacy_name}.csv"
        elif kind == "size":
            path = project_root / f"sim_dmm/out/tests/test_suite_SIZE_{legacy_name}_R_300.csv"
        else:
            path = project_root / f"sim_dmm/out/tests/test_suite_POWER_{legacy_name}_eff_{effect:g}_R_300.csv"
        archived_rows = _read_csv(path, inputs, project_root)
        pi, alpha = _legacy_test_parameters(hypothesis, kind, effect)
        matches = (cell["n"] == 3000 and cell["K"] == 3 and cell["p"] == 3
                   and _same_parameters(cell, pi, alpha)
                   and (hypothesis not in ("T3", "T4") or cell["component"] == (0 if hypothesis == "T3" else 1)))
        for test in TESTS:
            for level in LEVELS:
                candidates = [row for row in archived_rows or [] if abs(float(row["Level"])-level) < 1e-12]
                if kind == "curve":
                    candidates = [row for row in candidates if abs(float(row["EffectSize"])-effect) < 1e-12]
                    field = {"lrt": "LRTPower", "wald": "WaldPower", "score": "ScorePower"}[test]
                else:
                    candidates = [row for row in candidates if row["Test"].lower() == f"{hypothesis}_{test}".lower()]
                    field = "RejectionRate"
                if len(candidates) > 1:
                    raise ValueError("Ambiguous archived test summary row")
                old_value = float(candidates[0][field]) if candidates else None
                status = "same_design" if matches and candidates else "different_design" if not matches else "archive_missing"
                result = cell["tests"][test]
                row = _difference_row(cell, test, f"rejection_rate_at_{level:g}", old_value,
                    result["levels"][str(level)]["valid_only_rate"], status,
                    "Descriptive aggregate comparison, not paired evidence; invalid revised tests have separate denominators."
                    if matches else "DGP or labelled hypothesis differs; no before/after numerical delta is attributed to corrections.",
                    str(path.relative_to(project_root)))
                row.update({"level": level, "attempted": cell["attempted"], "valid": result["valid"],
                            "invalid": result["invalid"],
                            "all_attempts_rejection_bounds": result["levels"][str(level)]["all_attempts_rejection_bounds"]})
                comparisons.append(row)
    return {"input_sha256": inputs, "comparisons": comparisons,
            "status_counts": dict(Counter(row["comparison_status"] for row in comparisons)),
            "limitations": ["Archived aggregate summaries do not establish paired Monte Carlo differences.",
                            "S1/S3 matching original raw runs remain unresolved; same-design deltas do not resolve this provenance.",
                            "New null-centred power DGPs are compared numerically only if their complete generating parameters match an archived DGP.",
                            "Marginal transformed intervals are reported separately; they are not an exact replay of a multivariate ALR construction."]}


def _write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_campaign(records, output, project_root):
    """Write new summary artifacts; every output filename is exclusive."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    filenames = ("summary.json", "estimation_summary.csv", "test_summary.csv",
                 "archived_comparison.json", "archived_comparison.csv", "comparison.txt")
    if any((output/name).exists() for name in filenames):
        raise FileExistsError("Campaign summary output already exists; select a fresh directory")
    summary = summarise_campaign(records)
    comparison = compare_archives(summary, project_root)
    write_json(output / "summary.json", summary)
    estimation_rows = []
    for cell in summary["estimation_cells"]:
        for row in cell["parameters"]:
            flat = {**{key: cell.get(key) for key in CELL_FIELDS},
                    **{key: value for key, value in row.items() if key not in ("raw_interval", "transformed_interval")}}
            for prefix in ("raw", "transformed"):
                flat.update({f"{prefix}_{key}": value for key, value in row[f"{prefix}_interval"].items()})
            estimation_rows.append(flat)
    _write_csv(output / "estimation_summary.csv", estimation_rows)
    test_rows = []
    for cell in summary["test_cells"]:
        for test, result in cell["tests"].items():
            for level, stats in result["levels"].items():
                test_rows.append({**{key: cell.get(key) for key in CELL_FIELDS}, "test": test,
                                  "level": float(level), "attempted": cell["attempted"],
                                  "valid": result["valid"], "invalid": result["invalid"], **stats})
    _write_csv(output / "test_summary.csv", test_rows)
    write_json(output / "archived_comparison.json", comparison)
    _write_csv(output / "archived_comparison.csv", comparison["comparisons"])
    lines = [f"Recorded {summary['attempted']} simulation attempts.",
             f"Estimation cells: {len(summary['estimation_cells'])}; hypothesis-test cells: {len(summary['test_cells'])}.",
             "Old results were read only; all numerical differences are descriptive.",
             f"Archive comparison status counts: {comparison['status_counts']}", ""]
    lines.extend(comparison["limitations"])
    lines.extend(["", "Estimation cells (maximum absolute differences from archived summary):"])
    for cell in summary["estimation_cells"]:
        matching = [row for row in comparison["comparisons"]
                    if all(row.get(key) == cell.get(key) for key in CELL_FIELDS)]
        changes = {}
        for metric in ("mean", "rmse", "mean_se", "cover"):
            differences = [abs(row["difference"]) for row in matching
                           if row["metric"] == metric and row["difference"] is not None]
            if differences:
                changes[metric] = max(differences)
        invalid = max((row["estimate_invalid"] for row in cell["parameters"]), default=0)
        lines.append(f"{cell['kind']} S{cell['scenario']} N={cell['n']}: "
                     f"attempted={cell['attempted']}, maximum invalid point-estimate count={invalid}, {changes}")
    lines.extend(["", "Hypothesis-test cells at nominal 5% (rejections / valid; invalid retained):"])
    for cell in summary["test_cells"]:
        rates = []
        for test, result in cell["tests"].items():
            value = result["levels"]["0.05"]
            rates.append(f"{test}={value['rejections']}/{result['valid']} "
                         f"(invalid={result['invalid']}, Wilson95={value['wilson_95_interval_valid_only']})")
        lines.append(f"{cell['kind']} {cell['hypothesis']} design={cell['design']} effect={cell['effect']} "
                     f"N={cell['n']}, diagnostic_only={cell.get('diagnostic_only', False)}: " + "; ".join(rates))
    with (output / "comparison.txt").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    from .campaign_plots import export_plots
    export_plots(summary, comparison, output, project_root)
    return summary
