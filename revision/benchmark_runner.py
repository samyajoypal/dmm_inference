"""Freeze, execute and summarise the approved paired reviewer benchmark.

Use prepare/run/status. The generated user-systemd command runs independently
of this chat with four single-threaded workers and an 8 GiB aggregate cap.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import resource
import shutil
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import warnings
from uuid import uuid4

import numpy as np

from .benchmark_design import make_tasks, reconstruct, sample_hash
from .records import REPOSITORY, create_run, write_json
from .run_campaign import digest, exclusive_record, live_json, service_command, utc, verify_frozen


LEGACY_ROOT = REPOSITORY / "vendor/legacy"
DEFAULT_R_LIBRARY = REPOSITORY / "revision_runs/dependencies-stage5/Rlibrary"
DEFAULT_PYTHON_LEGACY = REPOSITORY / "revision_runs/dependencies-stage5/Pythonlegacy"


def _copy_legacy(destination):
    files = []
    for family in ("dmm_gem", "dmm_newton", "vbdmm"):
        files += list((LEGACY_ROOT / "other_dmm_methods" / family).rglob("*.py"))
    files += [LEGACY_ROOT / name for name in (
        "fmvmm/__init__.py", "fmvmm/mixtures/__init__.py", "fmvmm/mixtures/DMM_Class.py",
        "fmvmm/utils/__init__.py", "fmvmm/utils/utils_dmm.py", "fmvmm/utils/utils_mixture.py")]
    manifest = {}
    for path in sorted(set(files)):
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(LEGACY_ROOT)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        manifest[str(relative)] = {"original": str(path), "sha256": digest(path)}
    return manifest


def prepare(profile, run_id=None, workers=4, r_library=DEFAULT_R_LIBRARY,
            python_legacy=DEFAULT_PYTHON_LEGACY, *, task_factory=None,
            configuration_overrides=None, runner_module="revision.benchmark_runner",
            approved_design_path=None, extra_inputs=None, service_wall_seconds=None):
    if workers not in (1, 2, 3, 4):
        raise ValueError("Approved worker limit is four")
    if profile == "production":
        dirty = subprocess.check_output(["git", "-C", str(REPOSITORY), "status", "--porcelain"], text=True)
        if dirty.strip():
            raise ValueError("Commit reviewed code before freezing production")
    r_library = Path(r_library).resolve()
    if not (r_library / "Compositional/DESCRIPTION").exists():
        raise ValueError("Project-local Compositional library is not ready")
    python_legacy = Path(python_legacy).resolve()
    if not python_legacy.is_dir():
        raise ValueError("Project-local legacy Python dependencies are not ready")
    tasks = (task_factory or make_tasks)(profile)
    output = create_run("benchmark", run_id)
    config = {"profile": profile, "workers": workers, "tasks": len(tasks),
              "method_timeout_seconds": 180, "r_start_timeout_seconds": 60,
              "legacy_timeout_seconds": 180, "r_library": str(r_library),
              "python_legacy": str(python_legacy),
              "point_score_max_per_observation": 1e-6, "curvature_relative_tolerance": 1e-7,
              "inference_whitened_score_tolerance": 1e-5,
              "higher_failed_likelihood_tolerance": 1e-7,
              "scope": "approved v2: p3/5,K candidates1..6; no high-dimensional or real data",
              "criterion_protocol": "Incomplete candidate grids unresolved; partial-grid diagnostic separate",
              "reuse_protocol": "Same samples; all benchmark fits new; accepted original estimates unchanged"}
    if configuration_overrides:
        if set(configuration_overrides) & {"profile", "workers", "tasks", "r_library", "python_legacy"}:
            raise ValueError("Configuration overrides may not replace execution identity or dependencies")
        config.update(configuration_overrides)
    write_json(output / "configuration.json", config)
    write_json(output / "tasks.json", tasks)
    source = output / "source"
    for directory in ("revision", "sim_dmm"):
        for path in sorted((REPOSITORY / directory).rglob("*")):
            if path.suffix not in (".py", ".R") or "__pycache__" in path.parts:
                continue
            target = source / path.relative_to(REPOSITORY)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for name in ("submission_manifest.json", "historical_runtime.json"):
        target = source / "revision/provenance" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPOSITORY / "revision/provenance" / name, target)
    baseline = json.loads((REPOSITORY / "revision/provenance/submission_manifest.json").read_text())["historical_source"]
    for name, expected in baseline["files"].items():
        if name.startswith("fmvmm/"):
            original = Path(baseline["root"]) / name
            if digest(original) != expected["sha256"]:
                raise ValueError(f"Historical source changed: {original}")
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, target)
    legacy = _copy_legacy(source / "vendor/legacy")
    write_json(output / "legacy_source_manifest.json", legacy)
    shutil.copy2(approved_design_path or REPOSITORY / "revision/additional_simulations_proposal_v2.json",
                 output / "approved_design.json")
    for name, path in (extra_inputs or {}).items():
        if Path(name).name != name or (output / name).exists():
            raise ValueError("Extra frozen input requires a new plain filename")
        shutil.copy2(path, output / name)
    r_manifest = {str(p.relative_to(r_library)): digest(p) for p in sorted(r_library.rglob("*")) if p.is_file()}
    write_json(output / "R_library_manifest.json", {"root": str(r_library), "sha256": r_manifest})
    py_manifest = {str(p.relative_to(python_legacy)): digest(p) for p in sorted(python_legacy.rglob("*"))
                   if p.is_file() and "__pycache__" not in p.parts}
    write_json(output / "Python_legacy_manifest.json", {"root": str(python_legacy), "sha256": py_manifest})
    command = service_command(output)
    command[command.index("revision.run_campaign")] = runner_module
    if service_wall_seconds is not None:
        if not isinstance(service_wall_seconds, int) or service_wall_seconds <= 0:
            raise ValueError("Service time limit must be a positive integer")
        command.insert(1, f"--property=RuntimeMaxSec={service_wall_seconds}s")
    write_json(output / "service.json", {"unit": f"dmm-{output.name}.service", "command": command})
    with (output / "launch_service.sh").open("x") as handle:
        handle.write("#!/bin/sh\nset -eu\nexec "+shlex.join(command)+"\n")
    frozen = [p for p in output.rglob("*") if p.is_file()]
    write_json(output / "frozen_manifest.json", {"created_utc": utc(),
        "sha256": {str(p.relative_to(output)): digest(p) for p in frozen}})
    (output / "replicates").mkdir()
    (output / "work").mkdir()
    write_json(output / "status.json", {"status": "prepared", "total": len(tasks), "completed": 0})
    print(output, flush=True)
    return output


@contextmanager
def deadline(seconds):
    old = signal.getsignal(signal.SIGALRM)
    def expired(_signum, _frame):
        raise TimeoutError(f"Per-method time limit {seconds:g}s exceeded")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _safe_value(value):
    """Retain explicit nonfinite diagnostics as null, never a numerical zero."""
    if isinstance(value, np.ndarray):
        return _safe_value(value.tolist())
    if isinstance(value, np.generic):
        return _safe_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _safe_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe_value(v) for v in value]
    return value


def _legacy(X, truth, method, K, seed, scratch, config):
    from .benchmark_core import metrics, point_diagnostics
    from .likelihood import evaluate
    out = scratch / (method+".json")
    command = [sys.executable, "-B", "-m", "revision.benchmark_legacy", "--method", method,
               "--input", str(scratch / "X.npy"), "--output", str(out), "--K", str(K),
               "--seed", str(seed), "--vendor", str(REPOSITORY / "vendor/legacy")]
    result = subprocess.run(command, timeout=config["legacy_timeout_seconds"],
                            capture_output=True, text=True, check=False,
                            env={**os.environ, "PYTHONPATH": str(REPOSITORY)+os.pathsep+config["python_legacy"]})
    if not out.exists():
        raise ValueError(f"Legacy adapter exit {result.returncode}: {result.stderr[-2000:]}")
    native = json.loads(out.read_text())
    row = {"method": method, "K": K, "point_valid": False, "native": native,
           "scope": "known-K native historical algorithm; no ordinary BIC comparison"}
    if native["status"] == "returned":
        pi, alpha = np.asarray(native["pi"]), np.asarray(native["alpha"])
        ev, diagnostics = point_diagnostics(X, pi, alpha)
        # Legacy clustering evaluates its native finite returned model. Report
        # its likelihood stationarity separately; do not relabel as MLE.
        row.update(point_valid=True, pi=pi, alpha=alpha, log_likelihood=ev.log_likelihood,
                   labels=ev.responsibilities.argmax(axis=1), likelihood_diagnostics=diagnostics,
                   validity_basis="Finite native predictive output; likelihood convergence not certified")
        metrics(row, truth)
    return row


def execute(task, config, output, *, reconstruct_task=None, fit_dmm_impl=None):
    from .benchmark_core import (METHODS, MIXTURES, coordinates, fit_cluster, fit_compositional,
                                 fit_dmm, fit_gmm, metrics, select_grid, shared_partitions, start_seeds)
    from .benchmark_inference import parameter_inference, wrong_K_inference
    from .archive_impact import alignment
    from .benchmark_legacy import LEGACY_METHODS
    from .likelihood import log_likelihood
    started = time.perf_counter()
    X, truth = (reconstruct_task or reconstruct)(task)
    source = task["reused_source"]
    if source and abs(log_likelihood(X, source["saved_pi"], source["saved_alpha"])-source["saved_log_likelihood"]) > 1e-7:
        raise ValueError("Saved-fit likelihood mismatch in reused dataset")
    scratch = Path(tempfile.mkdtemp(prefix=task["id"]+"-", dir=Path(output)/"work"))
    np.save(scratch / "X.npy", X, allow_pickle=False)
    np.save(scratch / "truth_labels.npy", truth, allow_pickle=False)
    Y = coordinates(X)
    rows, selections, inference = [], {}, {}
    record = {"task": task, "data_sha256": sample_hash(X), "scratch": str(scratch),
              "candidates": rows, "selection": selections, "inference": inference}
    for K in range(1, 7):
        partitions = shared_partitions(Y["ilr"], K, task["fit_seed"])
        for method in METHODS:
            if K == 1 and method not in MIXTURES:
                continue
            live_json(Path(output)/"work"/(task["id"]+"-progress.json"),
                      {"task": task["id"], "method": method, "K": K, "started_utc": utc(),
                       "completed_candidates": len(rows), "elapsed_seconds": time.perf_counter()-started})
            began = time.perf_counter()
            caught = []
            try:
                with warnings.catch_warnings(record=True) as caught, deadline(config["method_timeout_seconds"]):
                    warnings.simplefilter("always")
                    if method == "dmm":
                        row = (fit_dmm_impl or fit_dmm)(X, K, partitions)
                    elif method == "compositional":
                        row = fit_compositional(X, K, start_seeds(task["fit_seed"], K), scratch,
                              REPOSITORY / "revision/compositional_adapter.R", config["r_library"],
                              timeout=config["r_start_timeout_seconds"])
                    elif method.startswith("gmm_"):
                        row = fit_gmm(Y[method.split("_")[1]], K, partitions, method)
                    else:
                        row = fit_cluster(Y[method.split("_")[-1]], K,
                                          start_seeds(task["fit_seed"], K)[0], method)
                metrics(row, truth)
            except Exception as exc:
                row = {"method": method, "K": K, "point_valid": False,
                       "error": f"{type(exc).__name__}: {exc}"}
            if method == "dmm" and K == task["K"] and source and row.get("alpha") is not None:
                permutation = alignment(np.asarray(row["alpha"]), np.asarray(source["saved_alpha"]))
                row["comparison_to_saved_fit"] = {
                    "log_likelihood_gain": float(row["log_likelihood"]-source["saved_log_likelihood"]),
                    "higher_saved_likelihood": bool(source["saved_log_likelihood"] > row["log_likelihood"]+1e-7),
                    "max_alpha_difference_after_matching": float(np.max(np.abs(np.asarray(row["alpha"])[permutation]-source["saved_alpha"]))),
                    "max_pi_difference_after_matching": float(np.max(np.abs(np.asarray(row["pi"])[permutation]-source["saved_pi"]))),
                    "interpretation": "New fixed-start benchmark fit; original accepted fit unchanged"}
            # A failed uncertainty calculation must not erase a usable fit.
            if method == "dmm" and K in (task["K"]-1, task["K"], task["K"]+1):
                key = "known_K" if K == task["K"] else f"K{K}"
                try:
                    inference[key] = (parameter_inference(X, row, task["pi"], task["alpha"])
                                      if K == task["K"] else wrong_K_inference(X, row))
                except Exception as exc:
                    inference[key] = {"point_valid": row.get("point_valid", False),
                                      "error": f"{type(exc).__name__}: {exc}"}
            row.update(seconds=time.perf_counter()-began,
                       warnings=sorted(set(f"{w.category.__name__}: {w.message}" for w in caught)))
            row = _safe_value(row)
            exclusive_record(scratch / f"{method}-K{K}.json", row)
            rows.append(row)
    for method in METHODS:
        candidates = [r for r in rows if r["method"] == method]
        selections[method] = [select_grid(candidates, range(1, 7), crit) for crit in ("bic", "icl")] if method in MIXTURES else [select_grid(candidates, range(2, 7), "silhouette")]
    legacy = []
    record["legacy"] = legacy
    for method in LEGACY_METHODS:
        began = time.perf_counter()
        live_json(Path(output)/"work"/(task["id"]+"-progress.json"),
                  {"task": task["id"], "method": method, "K": task["K"], "started_utc": utc(),
                   "completed_candidates": len(rows), "elapsed_seconds": time.perf_counter()-started})
        try:
            row = _legacy(X, truth, method, task["K"], task["fit_seed"], scratch, config)
        except Exception as exc:
            row = {"method": method, "K": task["K"], "point_valid": False,
                   "error": f"{type(exc).__name__}: {exc}"}
        row["seconds"] = time.perf_counter()-began
        legacy.append(_safe_value(row))
    record.update(elapsed_seconds=time.perf_counter()-started,
                  peak_worker_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  peak_subprocess_rss_MiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024,
                  memory_note="process lifetime high-water marks; aggregate service memory is enforced separately")
    return _safe_value(record)


def _execute_save(task, config, output):
    started = time.perf_counter()
    try:
        record = execute(task, config, output)
    except Exception as exc:
        record = {"task": task, "error": f"{type(exc).__name__}: {exc}",
                  "elapsed_seconds": time.perf_counter()-started}
    exclusive_record(Path(output)/"replicates"/(task["id"]+".json"), record)
    return {"id": task["id"], "seconds": record["elapsed_seconds"], "error": record.get("error")}


def _csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def summarise(output):
    from .archive_impact import parameter_vectors
    from .benchmark_core import METHODS, MIXTURES, select_grid
    from .benchmark_legacy import LEGACY_METHODS
    output = Path(output)
    config = json.loads((output/"configuration.json").read_text())
    tasks = json.loads((output/"tasks.json").read_text())
    records = [json.loads(p.read_text()) for p in sorted((output/"replicates").glob("*.json"))]
    report = output / ("reports-"+time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())+"-"+uuid4().hex[:8])
    report.mkdir()
    write_json(report/"report_provenance.json", {
        "created_utc": utc(), "reporting_source": str(Path(__file__).resolve()),
        "reporting_source_sha256": digest(Path(__file__)),
        "helper_sha256": {name: digest(Path(__file__).with_name(name))
                          for name in ("benchmark_core.py", "benchmark_legacy.py", "archive_impact.py")},
        "configuration_sha256": digest(output/"configuration.json"),
        "tasks_sha256": digest(output/"tasks.json"),
        "frozen_run_manifest_sha256": digest(output/"frozen_manifest.json") if (output/"frozen_manifest.json").exists() else None,
        "replicate_sha256": {p.name: digest(p) for p in sorted((output/"replicates").glob("*.json"))}})
    task_by_id = {t["id"]: t for t in tasks}
    if len(task_by_id) != len(tasks):
        raise ValueError("Duplicate planned task identifiers")
    for record in records:
        if record["task"] != task_by_id.get(record["task"]["id"]):
            raise ValueError("Replicate task does not match the frozen design")
    planned_counts = Counter(t["cell"] for t in tasks)
    attempted_counts = Counter(r["task"]["cell"] for r in records)
    cells = {t["cell"]: t for t in tasks}
    expected = {cell: [(m, k) for m in METHODS for k in (range(1, 7) if m in MIXTURES else range(2, 7))]
                    + [(m, task["K"]) for m in LEGACY_METHODS] for cell, task in cells.items()}
    by_method = {(cell, method, K): [] for cell, entries in expected.items() for method, K in entries}
    selections, wrong, known, ordered = [], [], [], []
    templates = {name: {} for name in ("known_K", "wrong_K", "wrong_K_ordered_components")}
    for cell, task in cells.items():
        alpha = np.asarray(task["alpha"])
        p = alpha.shape[1]
        names, _, truths = parameter_vectors(np.asarray(task["pi"]), alpha)
        for information in ("Louis", "OPG"):
            for name, truth in zip(names, truths):
                templates["known_K"][(cell, information, None, name)] = float(truth)
        for K in (task["K"]-1, task["K"]+1):
            for name in [f"mixture_mean_{j+1}" for j in range(p)]+[f"mixture_variance_{j+1}" for j in range(p)]:
                templates["wrong_K"][(cell, "Louis", K, name)] = None
            names, _, _ = parameter_vectors(np.ones(K)/K, np.ones((K, p)))
            for name in names:
                templates["wrong_K_ordered_components"][(cell, "Louis", K, name)] = None
    for record in records:
        task = record["task"]
        candidates = record.get("candidates", [])+record.get("legacy", [])
        available = {(r["method"], r["K"]): r for r in candidates}
        if len(available) != len(candidates):
            raise ValueError("Duplicate method/K results in a replicate")
        for method, K in expected[task["cell"]]:
            row = available.get((method, K), {"method": method, "K": K, "point_valid": False,
                "error": record.get("error", "candidate output missing"), "seconds": None,
                "missing_candidate_output": True})
            by_method[(task["cell"], method, K)].append(row)
        for method in METHODS:
            criteria = ("bic", "icl") if method in MIXTURES else ("silhouette",)
            supplied = {s["criterion"]: s for s in record.get("selection", {}).get(method, [])}
            rows = [r for r in candidates if r["method"] == method]
            grid = range(1, 7) if method in MIXTURES else range(2, 7)
            items = [supplied.get(c, select_grid(rows, grid, c)) for c in criteria]
            for selection in items:
                chosen = selection["selected"]
                selections.append({"cell": task["cell"], "replicate": task["replicate"],
                    "method": method, "criterion": selection["criterion"], "complete_grid": selection["complete_grid"],
                    "true_K": task["K"], "selected_K": None if chosen is None else chosen["K"],
                    "ari": None if chosen is None else chosen["ari"], "nmi": None if chosen is None else chosen["nmi"],
                    "missing_K": json.dumps(selection["missing_K"])})
        for label, inference in record.get("inference", {}).items():
            if label == "known_K":
                for information, item in inference.get("by_information", {}).items():
                    if item.get("estimate") is None:
                        continue
                    for index, name in enumerate(item["names"]):
                        valid = item["valid_inference"]
                        known.append({"cell": task["cell"], "replicate": task["replicate"],
                            "information": information, "parameter": name, "truth": item["truth"][index],
                            "estimate": item["estimate"][index], "valid": valid,
                            "se": item["se"][index] if valid else None,
                            "raw_cover": int(item["raw_lower"][index] <= item["truth"][index] <= item["raw_upper"][index]) if valid else None,
                            "raw_width": item["raw_upper"][index]-item["raw_lower"][index] if valid else None,
                            "transformed_valid": item.get("valid_transformed_intervals", False),
                            "transformed_cover": int(item["transformed_lower"][index] <= item["truth"][index] <= item["transformed_upper"][index]) if item.get("valid_transformed_intervals") else None,
                            "transformed_width": item["transformed_upper"][index]-item["transformed_lower"][index] if item.get("valid_transformed_intervals") else None})
            elif inference.get("estimate") is not None:
                for index, name in enumerate(inference["names"]):
                    wrong.append({"cell": task["cell"], "replicate": task["replicate"], "K": inference["K"],
                        "parameter": name, "point_valid": inference["point_valid"], "estimate": inference["estimate"][index],
                        "se_valid": inference["se_valid"], "se": inference["se"][index] if inference["se_valid"] else None})
                component = inference.get("ordered_component_summary")
                if component:
                    for index, name in enumerate(component["names"]):
                        ordered.append({"cell": task["cell"], "replicate": task["replicate"], "K": inference["K"],
                            "parameter": name, "point_valid": inference["point_valid"], "estimate": component["estimate"][index],
                            "se_valid": component["valid_inference"], "se": component["se"][index] if component["valid_inference"] else None})
    summaries = []
    for (cell, method, K), rows in sorted(by_method.items()):
        valid = [r for r in rows if r.get("point_valid")]
        finite = [r for r in rows if r.get("ari") is not None]
        summaries.append({"cell": cell, "method": method, "K": K, "attempted": len(rows),
            "planned": planned_counts[cell], "not_attempted": planned_counts[cell]-len(rows),
            "valid": len(valid), "returned_labels": len(finite),
            "mean_ari_valid": float(np.mean([r["ari"] for r in valid])) if valid else None,
            "mean_nmi_valid": float(np.mean([r["nmi"] for r in valid])) if valid else None,
            "mean_ari_returned_diagnostic": float(np.mean([r["ari"] for r in finite])) if finite else None,
            "native_converged_true": sum(r.get("native", {}).get("native_converged") is True for r in rows),
            "native_converged_false": sum(r.get("native", {}).get("native_converged") is False for r in rows),
            "legacy_finite_output_not_MLE_claim": method in ("hard_dmm", "gdmm", "ndmm", "vdmm"),
            "missing_candidate_outputs": sum(r.get("missing_candidate_output", False) for r in rows),
            "timed_candidates": sum(r.get("seconds") is not None for r in rows),
            "mean_seconds": float(np.mean([r["seconds"] for r in rows if r.get("seconds") is not None]))
                            if any(r.get("seconds") is not None for r in rows) else None})
    _csv(report/"method_summary.csv", summaries)
    _csv(report/"selection_replicates.csv", selections)
    _csv(report/"known_K_inference_replicates.csv", known)
    _csv(report/"wrong_K_inference_replicates.csv", wrong)
    _csv(report/"wrong_K_ordered_components_replicates.csv", ordered)
    selection_groups = {(cell, method, criterion): [] for cell in cells for method in METHODS
                        for criterion in (("bic", "icl") if method in MIXTURES else ("silhouette",))}
    for item in selections:
        selection_groups.setdefault((item["cell"], item["method"], item["criterion"]), []).append(item)
    selection_summary = []
    for (cell, method, criterion), items in sorted(selection_groups.items()):
        row = {"cell": cell, "method": method, "criterion": criterion, "attempted": len(items),
               "planned": planned_counts[cell], "not_attempted": planned_counts[cell]-len(items),
               "resolved": sum(i["complete_grid"] for i in items),
               "unresolved": sum(not i["complete_grid"] for i in items)}
        row.update({f"selected_K{k}": sum(i["selected_K"] == k for i in items) for k in range(1, 7)})
        row.update(correct=sum(i["selected_K"] == i["true_K"] for i in items),
                   under=sum(i["selected_K"] is not None and i["selected_K"] < i["true_K"] for i in items),
                   over=sum(i["selected_K"] is not None and i["selected_K"] > i["true_K"] for i in items))
        selection_summary.append(row)
    _csv(report/"selection_summary.csv", selection_summary)
    for label, values in (("known_K", known), ("wrong_K", wrong), ("wrong_K_ordered_components", ordered)):
        groups = {key: [] for key in templates[label]}
        for item in values:
            groups.setdefault((item["cell"], item.get("information", "Louis"), item.get("K"), item["parameter"]), []).append(item)
        table = []
        for (cell, information, K, parameter), items in sorted(groups.items()):
            attempted = attempted_counts[cell]
            points = [i for i in items if i.get("point_valid", True)]
            valid = [i for i in points if i.get("valid", i.get("se_valid", False))]
            estimates = np.asarray([i["estimate"] for i in points])
            emp = float(np.std(estimates, ddof=1)) if len(points) > 1 else None
            mean_se = float(np.mean([i["se"] for i in valid])) if valid else None
            row = {"cell": cell, "information": information, "K": K, "parameter": parameter,
                   "planned": planned_counts[cell], "not_attempted": planned_counts[cell]-attempted,
                   "attempted": attempted, "point_valid": len(points), "SE_valid": len(valid),
                   "mean": float(np.mean(estimates)) if len(points) else None, "empirical_SD": emp,
                   "mean_SE": mean_se, "mean_SE_over_empirical_SD": mean_se/emp if mean_se is not None and emp else None,
                   "empirical_SD_SE_valid_subset": float(np.std([i["estimate"] for i in valid], ddof=1)) if len(valid)>1 else None}
            if label == "known_K":
                truth = points[0]["truth"] if points else templates[label].get((cell, information, K, parameter))
                covered = sum(i["raw_cover"] for i in valid)
                nvalid = len(valid)
                row.update(truth=truth, bias=float(np.mean(estimates)-truth) if len(points) else None,
                           rmse=float(np.sqrt(np.mean((estimates-truth)**2))) if len(points) else None,
                           raw_coverage=covered/nvalid if nvalid else None,
                           raw_mean_width=float(np.mean([i["raw_width"] for i in valid])) if valid else None,
                           raw_all_attempt_lower=covered/attempted if attempted else None,
                           raw_all_attempt_upper=(covered+attempted-nvalid)/attempted if attempted else None)
                if nvalid:
                    z=1.959963984540054; phat=covered/nvalid; denominator=1+z*z/nvalid
                    centre=(phat+z*z/(2*nvalid))/denominator
                    half=z*np.sqrt(phat*(1-phat)/nvalid+z*z/(4*nvalid*nvalid))/denominator
                    row.update(raw_Wilson_lower=centre-half, raw_Wilson_upper=centre+half)
                transformed = [i for i in valid if i["transformed_valid"]]
                row.update(transformed_valid=len(transformed),
                           transformed_coverage=float(np.mean([i["transformed_cover"] for i in transformed])) if transformed else None,
                           transformed_mean_width=float(np.mean([i["transformed_width"] for i in transformed])) if transformed else None)
            table.append(row)
        _csv(report/(label+"_summary.csv"), table)
    projected = None
    if config["profile"] == "pilot" and len(records) == len(tasks):
        cell_means = {cell: float(np.mean([r["elapsed_seconds"] for r in records if r["task"]["cell"] == cell]))
                      for cell in cells}
        projected = sum(config.get("production_repetitions_per_cell", 100)*v for v in cell_means.values()) / config["workers"] / 3600
    max_worker = max([r.get("peak_worker_rss_MiB", 0) for r in records] or [0])
    max_child = max([r.get("peak_subprocess_rss_MiB", 0) for r in records] or [0])
    estimated_peak = config["workers"]*(max_worker+max_child)/1024
    summary = {"profile": config["profile"], "completed": len(records), "planned": len(tasks),
        "execution_errors": sum("error" in r for r in records),
        "projected_production_wall_hours_at_workers": projected,
        "worker_count": config["workers"], "conservative_worker_plus_child_peak_GiB": estimated_peak,
        "cost_gate_passed": bool(projected is not None and projected <= config.get("production_wall_hours_limit", 6)
                                 and estimated_peak <= 8
                                 and not any("error" in r for r in records)),
        "cost_gate_note": "Cost only; root must inspect adapter validation/failures before production. Pilot excluded from production.",
        "reports": str(report)}
    write_json(report/"summary.json", summary)
    return summary


def run(output, *, worker=None, summarizer=None):
    output = Path(output).resolve()
    if REPOSITORY != output/"source":
        raise ValueError("Run from frozen source, not mutable checkout")
    with (output/".supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_frozen(output)
        for filename in ("R_library_manifest.json", "Python_legacy_manifest.json"):
            dependency_manifest = json.loads((output/filename).read_text())
            for name, expected in dependency_manifest["sha256"].items():
                if digest(Path(dependency_manifest["root"])/name) != expected:
                    raise ValueError(f"Dependency changed after freeze: {filename}/{name}")
        config = json.loads((output/"configuration.json").read_text())
        tasks = json.loads((output/"tasks.json").read_text())
        previous = {p.stem for p in (output/"replicates").glob("*.json")}
        remaining = [t for t in tasks if t["id"] not in previous]
        completed = len(previous)
        started = time.perf_counter()
        live_json(output/"status.json", {"status": "running", "completed": completed, "total": len(tasks), "started_utc": utc()})
        with ProcessPoolExecutor(max_workers=config["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
            pending = {pool.submit(worker or _execute_save, task, config, str(output)): task["id"] for task in remaining}
            while pending:
                ready, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                for future in ready:
                    result = future.result()
                    pending.pop(future)
                    completed += 1
                    print(json.dumps(result), flush=True)
                live_json(output/"status.json", {"status": "running", "completed": completed, "total": len(tasks),
                    "elapsed_seconds": time.perf_counter()-started, "updated_utc": utc()})
        summary = (summarizer or summarise)(output)
        live_json(output/"status.json", {"status": "complete", "completed": completed, "total": len(tasks),
            "elapsed_seconds": time.perf_counter()-started, "finished_utc": utc(), "summary": summary})
        print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--profile", choices=("pilot", "production"), required=True)
    prep.add_argument("--run-id")
    prep.add_argument("--workers", type=int, default=4)
    prep.add_argument("--r-library", type=Path, default=DEFAULT_R_LIBRARY)
    prep.add_argument("--python-legacy", type=Path, default=DEFAULT_PYTHON_LEGACY)
    for label in ("run", "status", "summarise"):
        item = sub.add_parser(label); item.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.profile, args.run_id, args.workers, args.r_library, args.python_legacy)
    elif args.command == "run":
        run(args.directory)
    elif args.command == "summarise":
        print(json.dumps(summarise(args.directory)), flush=True)
    else:
        print((args.directory/"status.json").read_text())


if __name__ == "__main__":
    main()
