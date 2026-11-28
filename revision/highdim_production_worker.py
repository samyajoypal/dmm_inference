"""400-task well-separated mean/precision study, reusing the validated engine.

Each cell has 100 independent production replicates. Pilot seeds/results are
excluded. Only the orchestration and production bookkeeping differ from the
pilot; the fitting, information, target and hypothesis-test functions are shared.
Large-dimensional execution requires the authorised Slurm allocation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np
import scipy

from .highdim_fitting import fit
from .highdim_worker import (
    _atomic, _fit_record, deadline, estimation_targets, generate, global_tests,
    well_separated_parameters,
)


DESIGN = "well-separated-v1"
REPETITIONS = 100
CELL_SETTINGS = ((10000, (2., 4.)), (10000, (2., 6.)),
                 (15000, (2., 4.)), (15000, (2., 6.)))
SEED_NAMESPACE = 43000
MAX_SECONDS = 14100


def task_specification(index, *, validation_p=None):
    if (isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
            or not 0 <= index < REPETITIONS*len(CELL_SETTINGS)):
        raise ValueError("Production task index must be an integer in 0..399")
    if validation_p is not None and validation_p not in (3, 5, 20):
        raise ValueError("Local validation permits only p=3,5,20")
    index = int(index)
    cell, replicate = divmod(index, REPETITIONS)
    production_p, shape_pair = CELL_SETTINGS[cell]
    p = production_p if validation_p is None else int(validation_p)
    n = 500 if validation_p is None else 240
    seeds = np.random.SeedSequence([20261125, SEED_NAMESPACE, index,
                                   int(validation_p or 0)]).generate_state(4)
    return {"task_index": index, "cell": cell, "replicate": replicate,
            "N": n, "p": p, "production_p": production_p, "K": 2,
            "shape_pair": shape_pair, "separation_design": DESIGN,
            "pilot_only": False, "production": True,
            "validation_only": validation_p is not None,
            "seed_namespace": SEED_NAMESPACE, "data_seed": int(seeds[0]),
            "fit_seeds": [int(seed) for seed in seeds[1:]]}


def plan_specifications():
    """Return the complete frozen 400-task manifest, without generating data."""
    return [task_specification(index) for index in range(REPETITIONS*len(CELL_SETTINGS))]


def _check_allocation(index):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("High-dimensional production requires a Slurm compute allocation")
    if "SLURM_ARRAY_TASK_ID" in os.environ and int(os.environ["SLURM_ARRAY_TASK_ID"]) != index:
        raise ValueError("Requested task index differs from the Slurm array task")
    if int(os.environ.get("SLURM_CPUS_PER_TASK", "1")) != 1:
        raise ValueError("Approved production uses one CPU per task")
    if "SLURM_MEM_PER_NODE" in os.environ and not 0 < int(os.environ["SLURM_MEM_PER_NODE"]) <= 16384:
        raise ValueError("Approved production permits at most 16 GiB per task")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(key, "1") != "1":
            raise ValueError(f"Approved production requires {key}=1")


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _save_data(output, X, labels, pi, alpha):
    temporary = output/"data.tmp.npz"
    np.savez_compressed(temporary, X=X, labels=labels, pi=pi, alpha=alpha)
    os.link(temporary, output/"data.npz")
    temporary.unlink()


def clustering_diagnostics(gamma, true_labels):
    """Evaluate K=2 assignments after fitting; truth never enters the fit."""
    gamma, truth = np.asarray(gamma, dtype=float), np.asarray(true_labels)
    if (gamma.ndim != 2 or gamma.shape[1] != 2 or len(gamma) < 2
            or truth.shape != (len(gamma),) or not np.all(np.isin(truth, (0, 1)))
            or not np.all(np.isfinite(gamma)) or np.any(gamma < 0) or np.any(gamma > 1)
            or not np.allclose(gamma.sum(1), 1., rtol=0, atol=1e-8)):
        raise ValueError("Require binary labels and finite two-component posterior probabilities")
    truth = truth.astype(np.int64)
    predicted = gamma.argmax(1)
    table = np.bincount(2*truth+predicted, minlength=4).reshape(2, 2)
    true_counts, fitted_counts = table.sum(1), table.sum(0)
    pair_count = lambda counts: float(np.sum(counts*(counts-1)//2))
    joint_pairs = pair_count(table)
    true_pairs, fitted_pairs = pair_count(true_counts), pair_count(fitted_counts)
    total_pairs = len(truth)*(len(truth)-1)/2.
    expected_pairs = true_pairs*fitted_pairs/total_pairs
    denominator = (true_pairs+fitted_pairs)/2.-expected_pairs
    # A zero denominator occurs for identical degenerate partitions; as with
    # the usual adjusted Rand definition, perfect agreement then has ARI=1.
    ari = (joint_pairs-expected_pairs)/denominator if denominator else 1.
    direct = int(np.trace(table))
    maximum = gamma.max(1)
    return {"valid": True, "ARI": float(ari),
            "permutation_invariant_accuracy": max(direct, len(truth)-direct)/len(truth),
            "mean_max_posterior": float(maximum.mean()),
            "min_max_posterior": float(maximum.min()),
            "true_class_counts": true_counts.tolist(),
            "fitted_class_counts": fitted_counts.tolist(),
            "contingency_table": table.tolist(), "evaluation_only": True}


def run_task(index, output_root, *, max_seconds=MAX_SECONDS, validation_p=None):
    specification = task_specification(index, validation_p=validation_p)
    if not np.isfinite(max_seconds) or not 1 <= max_seconds <= MAX_SECONDS:
        raise ValueError("Application deadline must be between 1 and 14100 seconds")
    if validation_p is None:
        _check_allocation(index)
    output = Path(output_root)/f"task-{index:03d}"
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    code_paths = [Path(__file__), Path(__file__).with_name("highdim_worker.py"),
                  Path(__file__).with_name("highdim_fitting.py"),
                  Path(__file__).with_name("highdim_information.py")]
    p, n = specification["p"], specification["N"]
    low, high = specification["shape_pair"]
    precision = p*(low+high)/2.
    record = {**specification, "delta": None, "status": "running",
              "started_UTC": datetime.now(timezone.utc).isoformat(),
              "environment": {"python": sys.version, "numpy": np.__version__,
                  "scipy": scipy.__version__, "platform": platform.platform(),
                  "node": platform.node(), "cpu_model": _cpu_model(),
                  "SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID"),
                  "SLURM_ARRAY_TASK_ID": os.environ.get("SLURM_ARRAY_TASK_ID"),
                  "SLURM_CPUS_PER_TASK": os.environ.get("SLURM_CPUS_PER_TASK"),
                  "SLURM_MEM_PER_NODE": os.environ.get("SLURM_MEM_PER_NODE"),
                  "threads": {key: os.environ.get(key) for key in
                              ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}},
              "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in code_paths},
              "meanprecision_DGP": {"weights": [.5, .5], "precision_per_component": precision,
                  "mean_first_half_component1": high/precision,
                  "mean_second_half_component1": low/precision,
                  "component2": "reverse the two mean blocks",
                  "odd_validation_coordinate": "shared midpoint shape" if p % 2 else None,
                  "alpha_equals": "precision times mean; all shapes are at least 2",
                  "separation": "fixed per-coordinate contrast, not shrinking with dimension"},
              "settings": {"starts_full": 4, "starts_restricted": 4, "null_warm_start": True,
                  "restricted_start_rule": "both assignments of the saved unrestricted fit, then both assignments of one data-derived start",
                  "em_max_iter": 100, "polish_max_iter": 1000, "gradient_tolerance": 1e-5,
                  "minimum_structured_information_rcond": 1e-12,
                  "application_deadline_seconds": max_seconds,
                  "raw_data_retained": True, "replicates_per_cell": REPETITIONS},
              "method": "Unchanged validated exact meanprecision EM, cached sufficient statistics, exact-likelihood L-BFGS and structured Newton polishing. No Stirling or moment approximation of the fitted density.",
              "matching_rule": "Estimation uses global Hungarian alignment; Wald matches only the fixed null shape vector and flags numerical ties.",
              "global_null": "One component shape vector equals the specified generating alpha_1; nuisance parameters fitted under the restriction. Null-fit warm start is distinct from an oracle unrestricted initialisation."}
    _atomic(output/"design.json", record, exclusive=True)

    def progress(stage):
        _atomic(output/"progress.json", {"stage": stage,
                "elapsed_seconds": time.perf_counter()-started,
                "UTC": datetime.now(timezone.utc).isoformat()})

    def callbacks(stage):
        return {"on_start": lambda index, seed: progress(f"{stage}:start-{index}:seed-{seed}"),
                "on_finish": lambda result: _atomic(output/f"{stage}-start-{result['start_index']:02d}.json", result, exclusive=True)}

    try:
        with deadline(max_seconds):
            pi, alpha, v = well_separated_parameters(p, low, high)
            X, labels = generate(n, pi, alpha, specification["data_seed"])
            record["data_sha256"] = hashlib.sha256(X.astype("<f8").tobytes(order="C")).hexdigest()
            record["generating_pi"], record["generating_alpha"] = pi, alpha
            record["generating_tau"] = alpha.sum(axis=1)
            record["generating_mu"] = alpha/alpha.sum(axis=1)[:, None]
            _save_data(output, X, labels, pi, alpha)
            seeds = specification["fit_seeds"]
            progress("unrestricted_fit")
            full = fit(X, seed=seeds[0], **callbacks("unrestricted"))
            _atomic(output/"full_initial.json", _fit_record(full), exclusive=True)
            progress("restricted_fit")
            null = fit(X, seed=seeds[1], fixed_alpha=alpha[0],
                       initial=(full.pi, full.alpha), **callbacks("restricted"))
            _atomic(output/"restricted.json", _fit_record(null), exclusive=True)
            progress("unrestricted_null_warm_start")
            warm = fit(X, seed=seeds[2], initial=(null.pi, null.alpha), n_starts=1,
                       **callbacks("null-warm"))
            _atomic(output/"full_null_warm.json", _fit_record(warm), exclusive=True)
            full_starts = full.starts+warm.starts
            if warm.log_likelihood > full.log_likelihood:
                full = warm
            full.starts = full_starts
            progress("inference")
            record["full"], record["restricted"] = _fit_record(full), _fit_record(null)
            try:
                record["clustering"] = (clustering_diagnostics(full.information.gamma, labels)
                                        if full.success else {"valid": False, "reason": full.reason})
            except TimeoutError:
                raise
            except Exception as exc:
                record["clustering"] = {"valid": False, "reason": f"{type(exc).__name__}: {exc}"}
            try:
                record["estimation"] = (estimation_targets(full, pi, alpha, v) if full.success
                                        else {"valid": False, "reason": full.reason})
            except TimeoutError:
                raise
            except Exception as exc:
                record["estimation"] = {"valid": False, "reason": f"{type(exc).__name__}: {exc}"}
            try:
                record["tests"] = global_tests(X, full, null, alpha[0])
            except TimeoutError:
                raise
            except Exception as exc:
                record["tests"] = {name: {"valid": False, "reason": f"{type(exc).__name__}: {exc}"}
                                   for name in ("LRT", "Wald", "Score")}
            record["status"] = "completed"
    except Exception as exc:
        record.update({"status": "timed_out" if isinstance(exc, TimeoutError) else "failed",
                       "error": f"{type(exc).__name__}: {exc}"})
    record["elapsed_seconds"] = time.perf_counter()-started
    record["peak_RSS_MiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.
    record["finished_UTC"] = datetime.now(timezone.utc).isoformat()
    _atomic(output/"result.json", record, exclusive=True)
    progress(record["status"])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-index", type=int, required=True, help="Production index 0..399")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    parser.add_argument("--validation-p", type=int, choices=(3, 5, 20))
    args = parser.parse_args()
    result = run_task(args.task_index, args.output_dir, max_seconds=args.max_seconds,
                      validation_p=args.validation_p)
    print(json.dumps({key: result[key] for key in
                     ("task_index", "cell", "replicate", "status", "elapsed_seconds", "peak_RSS_MiB")}))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
