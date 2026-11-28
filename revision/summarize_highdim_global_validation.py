"""Read-only calibration summaries with complete planned-task denominators."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.stats import chi2

from .highdim_global_validation_worker import LEVELS, TEST_NAMES, plan_specifications, _same_json
from .highdim_worker import _atomic
from .summarize_precision_validation import finite, wilson


QUANTILE_PROBABILITIES = (0., .01, .05, .25, .5, .75, .95, .99, 1.)


def distribution(values):
    values = [float(value) for value in values if finite(value)]
    return {"count": len(values), "mean": float(np.mean(values)) if values else None,
            "SD": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "quantiles": {f"{q:.2f}": float(np.quantile(values, q)) if values else None
                          for q in QUANTILE_PROBABILITIES}}


def _spec_check(record, spec):
    for key, expected in spec.items():
        if key not in record or not _same_json(record[key], expected):
            raise ValueError(f"Task {spec['task_index']}: frozen specification mismatch for {key}")


def _fingerprint_check(value, label):
    if not isinstance(value, dict) or not value or any(
        not isinstance(name, str) or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
        for name, digest in value.items()
    ):
        raise ValueError(f"Missing or malformed source fingerprint: {label}")


def load_records(results_dir, *, pilot=False):
    root = Path(results_dir).resolve()
    if (root / "results").is_dir():
        root = root / "results"
    if not root.is_dir():
        raise ValueError("Results directory does not exist")
    specs = plan_specifications(pilot=pilot)
    records, attempted, file_hashes = {}, set(), {}
    worker_hashes, original_hashes = None, None
    read_errors = {}
    for directory in sorted(root.glob("task-*")):
        if not directory.is_dir():
            continue
        match = re.fullmatch(r"task-(\d{3})", directory.name)
        if not match or int(match[1]) >= len(specs):
            raise ValueError(f"Unexpected task directory: {directory.name}")
        index = int(match[1])
        attempted.add(index)
        for name in ("design.json", "result.json"):
            path = directory / name
            if not path.exists():
                continue
            raw = path.read_bytes()
            file_hashes[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
            try:
                record = json.loads(raw)
            except (ValueError, UnicodeDecodeError) as exc:
                read_errors[f"{index}:{name}"] = f"{type(exc).__name__}: {exc}"
                continue
            _spec_check(record, specs[index])
            fingerprints = record.get("source_sha256")
            _fingerprint_check(fingerprints, f"task {index} {name}")
            if worker_hashes is None:
                worker_hashes = fingerprints
            elif fingerprints != worker_hashes:
                raise ValueError("Mixed worker source fingerprints; summarize separate frozen versions separately")
            if name != "result.json":
                continue
            if record.get("status") not in ("completed", "failed", "timed_out"):
                raise ValueError(f"Task {index}: final result has a nonterminal status")
            original = record.get("input_provenance", {}).get("source_code_sha256")
            if original is not None:
                _fingerprint_check(original, f"original source task {index}")
                if original_hashes is None:
                    original_hashes = original
                elif original_hashes != original:
                    raise ValueError("Mixed original precision source fingerprints")
            # Full p-dimensional vectors and optimizer traces stay in raw files.
            compact = {key: record.get(key) for key in (
                "task_index", "cell", "status", "error", "numerical_valid", "tests",
                "elapsed_seconds", "peak_RSS_MiB", "full_selection", "saved_full_revalidation",
                "restricted_feasible_check", "saved_full_tests_diagnostic_only", "data_sha256",
            )}
            for label in ("full", "restricted"):
                compact[label] = {key: record.get(label, {}).get(key) for key in ("success", "reason", "gradient_norm", "log_likelihood")}
            compact["source_files_sha256"] = record.get("input_provenance", {}).get("source_files_sha256")
            compact["source_task_dir"] = record.get("input_provenance", {}).get("source_task_dir")
            records[index] = compact
    return root, records, attempted, file_hashes, worker_hashes, original_hashes, read_errors


def _test_failure(record, name, df):
    if record is None:
        return "missing_final_record"
    if record.get("status") != "completed":
        return f"{record.get('status', 'unknown_status')}:{record.get('error') or 'no_detail'}"
    row = (record.get("tests") or {}).get(name)
    if not isinstance(row, dict):
        return "missing_test_output"
    if row.get("valid") is not True:
        return row.get("reason") or "invalid_test_without_reason"
    if record.get("full", {}).get("success") is not True or record.get("restricted", {}).get("success") is not True:
        return "test_claims_valid_with_invalid_full_or_restricted_fit"
    if row.get("df") != df or not finite(row.get("statistic")) or row["statistic"] < 0:
        return "test_statistic_or_degrees_of_freedom_invalid"
    if not finite(row.get("pvalue")) or not 0 <= row["pvalue"] <= 1:
        return "pvalue_invalid"
    if not np.isclose(row["pvalue"], chi2.sf(row["statistic"], df), rtol=1e-10, atol=1e-14):
        return "pvalue_disagrees_with_recorded_statistic"
    for level in LEVELS:
        if row.get(f"reject_{level:.2f}") is not bool(row["pvalue"] < level):
            return f"recorded_decision_disagrees_with_pvalue:{level:.2f}"
    return None


def summarize_test(indexes, records, name, df, *, attempted=None):
    failures = Counter()
    observations = []
    invalid_tasks = {}
    for index in indexes:
        record = records.get(index)
        reason = _test_failure(record, name, df)
        if reason is not None:
            failures[reason] += 1
            invalid_tasks[str(index)] = reason
        else:
            observations.append(record["tests"][name])
    n, planned = len(observations), len(indexes)
    rates = {}
    for level in LEVELS:
        rejected = sum(row["pvalue"] < level for row in observations)
        proportion = rejected / n if n else None
        rates[f"{level:.2f}"] = {
            "nominal_level": level, "rejected": int(rejected), "valid_denominator": n,
            "rejection_rate": proportion, "Wilson95": wilson(rejected, n),
            "Monte_Carlo_SE": float(np.sqrt(proportion * (1 - proportion) / n)) if n else None,
            "all_planned_rejection_bounds": [rejected / planned, (rejected + planned - n) / planned] if planned else [None, None],
            "primary": name in ("LRT", "Wald") and level == .05,
        }
    return {
        "name": name, "df": df, "primary_test": name in ("LRT", "Wald"),
        "secondary_test": name == "Score", "planned": planned,
        "attempted": sum(index in (records if attempted is None else attempted) for index in indexes),
        "final_records": sum(index in records for index in indexes),
        "valid": n, "invalid_or_missing": planned - n,
        "failure_reasons": dict(sorted(failures.items())), "invalid_tasks": invalid_tasks,
        "levels": rates,
        "statistic": distribution([row["statistic"] for row in observations]),
        "statistic_over_df": distribution([row["statistic"] / df for row in observations]),
        "chi_square_percentile": distribution([chi2.cdf(row["statistic"], df) for row in observations]),
        "chi_square_reference_quantiles": {f"{q:.2f}": float(chi2.ppf(q, df)) for q in QUANTILE_PROBABILITIES if 0 < q < 1},
        "denominator_note": "Rates are conditional on valid tests; unavailable tests are retained as failures, never counted as nonrejections. All-planned bounds allow either outcome for unavailable tests.",
    }


def summarize_records(records, attempted, *, pilot=False):
    specs = plan_specifications(pilot=pilot)
    cells = []
    for cell in range(4):
        indexes = [spec["task_index"] for spec in specs if spec["cell"] == cell]
        spec = specs[indexes[0]]
        available = [records[index] for index in indexes if index in records]
        statuses = Counter(record["status"] for record in available)
        statuses["missing_final_record"] = len(indexes) - len(available)
        selection = Counter((record.get("full_selection") or {}).get("selected_full", "unavailable") for record in available)
        selection["missing_final_record"] = len(indexes) - len(available)
        rescues = [record["full_selection"] for record in available if (record.get("full_selection") or {}).get("triggered")]
        cells.append({
            "cell": cell, "N": spec["N"], "p": spec["p"], "shape_pair": spec["shape_pair"],
            "planned": len(indexes), "attempted": sum(index in attempted for index in indexes),
            "final_records": len(available), "status_counts": dict(statuses),
            "all_three_tests_numerically_valid": sum(
                all(_test_failure(records.get(index), name, spec["p"]) is None for name in TEST_NAMES)
                for index in indexes),
            "worker_reported_all_three_tests_valid": sum(record.get("numerical_valid") is True for record in available),
            "tests": {name: summarize_test(indexes, records, name, spec["p"], attempted=attempted) for name in TEST_NAMES},
            "full_selection_counts": dict(selection), "rescue_triggered_count": len(rescues),
            "rescue_likelihood_improvement": distribution([
                item["rescue_log_likelihood"] - item["saved_full_log_likelihood"]
                for item in rescues if finite(item.get("rescue_log_likelihood")) and finite(item.get("saved_full_log_likelihood"))
            ]),
            "restricted_feasible_projection_failure_count": sum(
                (record.get("restricted_feasible_check") or {}).get("passed") is False for record in available),
            "saved_full_recomputed_gradient_norm": distribution([
                (record.get("saved_full_revalidation") or {}).get("recomputed_gradient_norm") for record in available]),
            "elapsed_seconds": distribution([record.get("elapsed_seconds") for record in available]),
            "peak_RSS_MiB": distribution([record.get("peak_RSS_MiB") for record in available]),
        })
    return {
        "study": "highdim-global-null-validation-v1", "pilot_only": pilot,
        "planned": len(specs), "attempted": len(attempted), "final_records": len(records),
        "cells": cells, "primary_tests": ["LRT", "Wald"], "primary_level": .05,
        "secondary": "Score and the 1%/10% levels are secondary diagnostics.",
        "scope": "Global component-shape null calibration on reused ordinary precision-validation fits. Scalar precision correction is never used in these tests.",
        "interpretation": "These simulation results assess the chi-square approximation at the recorded N,p and separated design; good marginal precision coverage alone does not imply global-test validity.",
        "pilot_note": "Engineering pilots are excluded from production and are not calibration evidence." if pilot else "All 400 planned validation datasets retained; previous engineering pilots excluded.",
        "saved_vs_rescued_note": "Saved full fits are unchanged. The selected full fit changes only after a documented higher feasible null likelihood triggers one bounded unrestricted rescue. Saved-fit tests in these cases remain diagnostic-only raw records.",
    }


def report_text(summary):
    lines = ["HIGH-DIMENSIONAL GLOBAL-NULL VALIDATION", "",
             f"Planned: {summary['planned']}; attempted: {summary['attempted']}; final records: {summary['final_records']}.",
             summary["pilot_note"], summary["scope"],
             "Primary: LRT/Wald at 5%; secondary: Score and 1%/10% rejection rates.", ""]
    def number(value, *, percent=False):
        return "unavailable" if value is None else f"{value * (100 if percent else 1):.3f}"
    for cell in summary["cells"]:
        lines.extend([f"Cell {cell['cell']}: N={cell['N']}, p={cell['p']}, shapes={tuple(cell['shape_pair'])}",
                      f"Planned {cell['planned']}; attempted {cell['attempted']}; final {cell['final_records']}; statuses {cell['status_counts']}.",
                      f"Full fit selection: {cell['full_selection_counts']}; rescue triggers {cell['rescue_triggered_count']}."])
        for name in TEST_NAMES:
            test = cell["tests"][name]
            lines.append(f"  {name}: valid {test['valid']}/{test['planned']}; unavailable {test['invalid_or_missing']}.")
            for level in LEVELS:
                rate = test["levels"][f"{level:.2f}"]
                lo, hi = rate["Wilson95"]
                lines.append(f"    alpha={level:.2f}: {rate['rejected']}/{rate['valid_denominator']}; rate {number(rate['rejection_rate'], percent=True)}%; Wilson95 [{number(lo, percent=True)}, {number(hi, percent=True)}]%; MCSE {number(rate['Monte_Carlo_SE'], percent=True)} percentage points.")
            ratios = test["statistic_over_df"]["quantiles"]
            lines.append(f"    Statistic/df quantiles (5%,50%,95%): {number(ratios['0.05'])}, {number(ratios['0.50'])}, {number(ratios['0.95'])}.")
            if test["failure_reasons"]:
                lines.append(f"    Failure reasons: {test['failure_reasons']}")
        lines.append(f"Elapsed seconds mean {number(cell['elapsed_seconds']['mean'])}; maximum {number(cell['elapsed_seconds']['quantiles']['1.00'])}; peak RSS MiB maximum {number(cell['peak_RSS_MiB']['quantiles']['1.00'])}.")
        lines.append("")
    lines.extend(["Rates use valid-test denominators. Missing/invalid tests remain explicit; JSON includes worst-case all-planned rejection bounds.",
                  summary["saved_vs_rescued_note"], summary["interpretation"],
                  "Result-file, worker-source and original-source SHA256 receipts are retained in summary.json.", ""])
    return "\n".join(lines)


def summarize(results_dir, output_dir, *, pilot=False):
    root, records, attempted, hashes, worker_hashes, original_hashes, read_errors = load_records(results_dir, pilot=pilot)
    output = Path(output_dir).resolve()
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("Summary directory must be separate from raw results")
    summary = summarize_records(records, attempted, pilot=pilot)
    summary.update(created_UTC=datetime.now(timezone.utc).isoformat(), results_dir=str(root),
                   result_files_sha256=hashes, worker_source_sha256=worker_hashes,
                   original_precision_source_sha256=original_hashes, read_errors=read_errors,
                   summary_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   dataset_provenance={str(index): {key: record.get(key) for key in ("data_sha256", "source_files_sha256", "source_task_dir")}
                                       for index, record in records.items()})
    output.mkdir(parents=True, exist_ok=False)
    _atomic(output / "summary.json", summary, exclusive=True)
    with (output / "report.txt").open("x") as handle:
        handle.write(report_text(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    summary = summarize(args.results_dir, args.output_dir, pilot=args.pilot)
    print(json.dumps({key: summary[key] for key in ("planned", "attempted", "final_records")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
