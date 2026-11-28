"""Freeze/run/status for the fresh moderate-separation reviewer benchmark.

Reuses the original benchmark's immutable source snapshots, exclusive records,
single supervisor lock, dependency manifests and bounded systemd service. A
completed engineering pilot is required before a separate production freeze.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from . import benchmark_runner as base
from .moderate_benchmark_assessment import (POLICIES, STRICT_POLICY, add_comparator_intervals,
    apply_selection_policy, assess_saved)
from .moderate_benchmark_design import (FROZEN_DESIGN, FROZEN_DESIGN_SHA256, REPETITIONS,
    load_design, make_tasks, reconstruct, validate_task)
from .records import write_json
from .run_campaign import digest, exclusive_record, verify_frozen


STUDY = "moderate-separation-benchmark-v1"
PILOT_LIMIT_SECONDS = 3600
PRODUCTION_LIMIT_SECONDS = 33120  # 9.2 hours, the existing approved local ceiling.
OPTIMIZER = "five-start-with-deterministic-continuation-v1"


def _plan(path, selection_policy):
    plan = json.loads(Path(path).read_text())
    if plan.get("study") != STUDY or plan.get("selection_policy") != selection_policy:
        raise ValueError("Plan study/policy must match the requested frozen experiment")
    if selection_policy not in POLICIES:
        raise ValueError("Unknown selection policy")
    if plan.get("dmm_optimizer") != OPTIMIZER:
        raise ValueError("Plan must name the fixed five-start continuation optimizer")
    return plan


def _check_pilot(path, selection_policy):
    path = Path(path).resolve()
    verify_frozen(path)
    config = json.loads((path / "configuration.json").read_text())
    status = json.loads((path / "status.json").read_text())
    if (config.get("study"), config["profile"], config.get("selection_policy"), config.get("dmm_optimizer")) != (
            STUDY, "pilot", selection_policy, OPTIMIZER):
        raise ValueError("Pilot does not match the frozen production study/policy/optimizer")
    if status.get("status") != "complete" or status.get("completed") != 20:
        raise ValueError("All 20 engineering pilot datasets must complete before production freeze")
    if not status.get("summary", {}).get("cost_gate_passed"):
        raise ValueError("Engineering pilot must pass the runtime/memory/execution gate")
    # Fitting and validation semantics must not change silently after the pilot.
    manifest = json.loads((path / "frozen_manifest.json").read_text())["sha256"]
    names = ("benchmark_core.py", "benchmark_runner.py", "benchmark_inference.py", "benchmark_legacy.py",
             "moderate_fit.py", "moderate_benchmark_design.py", "moderate_benchmark_runner.py",
             "moderate_benchmark_assessment.py", "regular_local_selection.py", "finite_interior_selection_v2.py",
             "benchmark_design.py", "comparison_estimation.py", "separation_calibration.py", "archive_impact.py",
             "campaign_worker.py", "records.py", "run_campaign.py", "fitting.py", "likelihood.py",
             "inference.py", "opg.py", "compositional_adapter.R")
    for name in names:
        if manifest.get("source/revision/" + name) != digest(base.REPOSITORY / "revision" / name):
            raise ValueError(f"Reviewed execution source changed after engineering pilot: {name}")
    for relative, expected in manifest.items():
        if relative.startswith("source/sim_dmm/") and expected != digest(base.REPOSITORY / relative.removeprefix("source/")):
            raise ValueError(f"Simulation source changed after engineering pilot: {relative}")
    return {"directory": str(path), "frozen_manifest_sha256": digest(path / "frozen_manifest.json"),
            "status_sha256": digest(path / "status.json"),
            "observations_excluded_from_production": True,
            "gate": "Numerical execution, runtime and memory only; no performance-based launch gate"}


def prepare(profile, plan_path, selection_policy=STRICT_POLICY, *, run_id=None, workers=4,
            frozen_design=FROZEN_DESIGN, pilot_directory=None,
            r_library=base.DEFAULT_R_LIBRARY, python_legacy=base.DEFAULT_PYTHON_LEGACY):
    if profile not in REPETITIONS or workers not in (1, 2, 3, 4):
        raise ValueError("Only pilot/production with at most four workers is approved")
    _plan(plan_path, selection_policy)
    load_design(frozen_design)
    if profile == "production" and pilot_directory is None:
        raise ValueError("Production requires the separately completed engineering pilot")
    pilot = _check_pilot(pilot_directory, selection_policy) if profile == "production" else None
    overrides = {"study": STUDY, "selection_policy": selection_policy, "dmm_optimizer": OPTIMIZER,
        "selection_sensitivities": list(POLICIES),
        "calibration_design_sha256": FROZEN_DESIGN_SHA256,
        "production_repetitions_per_cell": 100, "production_wall_hours_limit": 9.2,
        "scope": "Two independently calibrated N500 S1/S2 cells; K1..6; no high-dimensional or real-data fits",
        "criterion_protocol": "Frozen finite-interior policy with strict/V1 sensitivity; incomplete grids unresolved",
        "reuse_protocol": "All paired datasets fresh; engineering pilot excluded from production",
        "mixture_starts": 5, "kmeans_starts": 20,
        "interval_protocol": "Fixed-K common Louis/OPG evaluator; no post-selection or native comparator interval claim",
        "density_test_size_per_cell": 20000, "pilot_provenance": pilot,
        "resources": {"workers": workers, "memory_GiB": 8,
            "wall_seconds": PILOT_LIMIT_SECONDS if profile == "pilot" else PRODUCTION_LIMIT_SECONDS},
        "publication_selection": "All prespecified cells and failures retained; no favorable-results launch gate"}
    return base.prepare(profile, run_id, workers, r_library, python_legacy,
        task_factory=lambda stage: make_tasks(stage, frozen_design),
        configuration_overrides=overrides, runner_module="revision.moderate_benchmark_runner",
        approved_design_path=Path(plan_path), extra_inputs={"calibration_design.json": Path(frozen_design)},
        service_wall_seconds=overrides["resources"]["wall_seconds"])


def execute(task, config, output):
    from .moderate_fit import fit_dmm
    if config.get("study") != STUDY or config.get("dmm_optimizer") != OPTIMIZER:
        raise ValueError("Unrecognized moderate-benchmark execution configuration")
    started = time.perf_counter()
    record = base.execute(task, config, output, reconstruct_task=reconstruct, fit_dmm_impl=fit_dmm)
    X, _ = reconstruct(task)
    apply_selection_policy(X, record, config["selection_policy"])
    add_comparator_intervals(X, record)
    record["elapsed_seconds"] = time.perf_counter() - started
    return base._safe_value(record)


def _execute_save(task, config, output):
    started = time.perf_counter()
    try:
        record = execute(task, config, output)
    except Exception as exc:
        record = {"task": task, "error": f"{type(exc).__name__}: {exc}",
                  "elapsed_seconds": time.perf_counter() - started}
    exclusive_record(Path(output) / "replicates" / (task["id"] + ".json"), record)
    return {"id": task["id"], "seconds": record["elapsed_seconds"], "error": record.get("error")}


def _wilson(success, denominator):
    if not denominator:
        return None, None
    z = 1.959963984540054
    fraction = success / denominator
    scale = 1 + z*z / denominator
    centre = (fraction + z*z / (2*denominator)) / scale
    half = z*np.sqrt(fraction*(1-fraction)/denominator + z*z/(4*denominator**2)) / scale
    return float(centre - half), float(centre + half)


def selection_sensitivity(records, tasks):
    from .benchmark_core import METHODS, MIXTURES
    planned = Counter(task["cell"] for task in tasks)
    attempted = Counter(record["task"]["cell"] for record in records)
    groups = {(cell, policy, method, criterion): Counter() for cell in planned for policy in POLICIES
              for method in METHODS for criterion in (("bic", "icl") if method in MIXTURES else ("silhouette",))}
    for record in records:
        task = record["task"]
        for policy in POLICIES:
            supplied = record.get("selection_by_policy", {}).get(policy, {})
            for method in METHODS:
                items = {item["criterion"]: item for item in supplied.get(method, [])}
                for criterion in (("bic", "icl") if method in MIXTURES else ("silhouette",)):
                    selected = items.get(criterion, {}).get("selected")
                    outcome = ("unresolved" if selected is None else "correct" if selected["K"] == task["K"]
                               else "under" if selected["K"] < task["K"] else "over")
                    groups[task["cell"], policy, method, criterion][outcome] += 1
    rows = []
    for (cell, policy, method, criterion), counts in groups.items():
        n = attempted[cell]
        lower, upper = _wilson(counts["correct"], n)
        rows.append({"cell": cell, "policy": policy, "method": method, "criterion": criterion,
            "planned": planned[cell], "attempted": n, "not_attempted": planned[cell] - n,
            **{key: counts[key] for key in ("correct", "under", "over", "unresolved")},
            "correct_rate_all_attempted": counts["correct"] / n if n else None,
            "correct_rate_all_planned": counts["correct"] / planned[cell],
            "correct_rate_Wilson_lower": lower, "correct_rate_Wilson_upper": upper})
    return rows


def technical_gate(records, tasks):
    """Gate execution integrity only, never bias, coverage, ARI or selected K."""
    from .benchmark_core import METHODS, MIXTURES
    from .benchmark_design import sample_hash
    from .benchmark_legacy import LEGACY_METHODS
    expected = {(method, K) for method in METHODS
                for K in (range(1, 7) if method in MIXTURES else range(2, 7))}
    tasks_by_id = {task["id"]: task for task in tasks}
    errors, method_failures = [], Counter()
    seen = set()
    for record in records:
        task = record["task"]
        identifier = task["id"]
        if task != tasks_by_id.get(identifier) or identifier in seen:
            errors.append({"id": identifier, "reason": "unplanned, changed or duplicate task"})
            continue
        seen.add(identifier)
        if "error" in record:
            errors.append({"id": identifier, "reason": "whole-task execution error"})
            continue
        X, _ = reconstruct(task)
        if sample_hash(X) != record.get("data_sha256"):
            errors.append({"id": identifier, "reason": "generated-data SHA256 mismatch"})
        rows = record.get("candidates", [])
        if len(rows) != len(expected) or {(r["method"], r["K"]) for r in rows} != expected:
            errors.append({"id": identifier, "reason": "missing or duplicated candidate attempt"})
        legacy = record.get("legacy", [])
        if (len(legacy) != len(LEGACY_METHODS)
                or {(r["method"], r["K"]) for r in legacy} != {(m, task["K"]) for m in LEGACY_METHODS}):
            errors.append({"id": identifier, "reason": "missing or duplicated native-method attempt"})
        for row in rows + legacy:
            if not row.get("point_valid"):
                method_failures[row["method"]] += 1
            error = row.get("error", "")
            if error.startswith(("FileNotFoundError:", "ModuleNotFoundError:", "ImportError:")):
                errors.append({"id": identifier, "method": row["method"], "reason": "adapter/dependency execution error", "error": error})
        if set(record.get("selection_by_policy", {})) != set(POLICIES):
            errors.append({"id": identifier, "reason": "missing selection-policy diagnostics"})
    return {"passed": not errors and len(seen) == len(tasks), "planned": len(tasks),
            "completed_records": len(records), "errors": errors,
            "recorded_candidate_failures_retained": dict(method_failures),
            "criteria": "Complete attempts, source/data identity and working adapters; no fitted-performance criterion"}


def summarise(output):
    output = Path(output)
    summary = base.summarise(output)
    report = Path(summary["reports"])
    tasks = json.loads((output / "tasks.json").read_text())
    records = [json.loads(path.read_text()) for path in sorted((output / "replicates").glob("*.json"))]
    for task in tasks:
        validate_task(task)
    integrity = technical_gate(records, tasks)
    write_json(report / "technical_gate.json", integrity)
    write_json(report / "comparative_estimation.json", base._safe_value(assess_saved(records, tasks)))
    base._csv(report / "selection_policy_sensitivity.csv", selection_sensitivity(records, tasks))
    write_json(report / "moderate_assessment_provenance.json", {
        "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                          ("moderate_benchmark_runner.py", "moderate_benchmark_assessment.py",
                           "comparison_estimation.py", "regular_local_selection.py", "finite_interior_selection_v2.py")},
        "known_K_inference_separate_from_K_selection": True,
        "native_comparator_algorithms_unchanged": True,
        "calibration_reference_classifier_is_not_a_fitted_comparison_result": True})
    summary["technical_gate_passed"] = integrity["passed"]
    summary["cost_gate_passed"] = summary["cost_gate_passed"] and integrity["passed"]
    summary["final_summary"] = str(report / "moderate_summary.json")
    write_json(report / "moderate_summary.json", summary)
    return summary


def run(output):
    config = json.loads((Path(output) / "configuration.json").read_text())
    if config.get("study") != STUDY:
        raise ValueError("Not a frozen moderate benchmark")
    base.run(output, worker=_execute_save, summarizer=summarise)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--profile", choices=tuple(REPETITIONS), required=True)
    prep.add_argument("--plan", type=Path, required=True)
    prep.add_argument("--selection-policy", choices=POLICIES, required=True)
    prep.add_argument("--run-id")
    prep.add_argument("--workers", type=int, default=4)
    prep.add_argument("--frozen-design", type=Path, default=FROZEN_DESIGN)
    prep.add_argument("--pilot-directory", type=Path)
    for command in ("run", "status", "summarise"):
        sub.add_parser(command).add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.profile, args.plan, args.selection_policy, run_id=args.run_id,
                workers=args.workers, frozen_design=args.frozen_design, pilot_directory=args.pilot_directory)
    elif args.command == "run":
        run(args.directory)
    elif args.command == "summarise":
        print(json.dumps(summarise(args.directory)), flush=True)
    else:
        print((args.directory / "status.json").read_text())


if __name__ == "__main__":
    main()
