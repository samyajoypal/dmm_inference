"""Global-null validation on immutable precision-validation datasets and fits.

This worker never regenerates data or applies the scalar precision correction
to a hypothesis test. It reads an existing precision run, verifies its inputs,
recomputes ordinary full-fit information and fits the restricted likelihood.
High-dimensional execution requires the separately authorised Slurm allocation.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import scipy
from scipy.stats import chi2

from .highdim_fitting import PilotFit, _boundary, fit
from .highdim_information import StructuredInformation, terms_from_logx, validate
from .highdim_production_worker import _check_allocation
from .highdim_worker import _atomic, _fit_record, deadline, global_tests, well_separated_parameters
from .precision_validation_production_worker import task_specification as production_source_spec
from .precision_validation_worker import task_specification as pilot_source_spec


SEED_MASTER = 20261126
PILOT_SEED_NAMESPACE = 49291
PRODUCTION_SEED_NAMESPACE = 50291
MAX_SECONDS = 14100
PILOT_MAX_SECONDS = 1740
LEVELS = (0.01, 0.05, 0.10)
TEST_NAMES = ("LRT", "Wald", "Score")
GRADIENT_TOLERANCE = 1e-5
ENGINE_SOURCES = (
    "highdim_fitting.py", "highdim_information.py", "highdim_worker.py",
    "highdim_production_worker.py", "precision_validation_worker.py",
    "precision_validation_production_worker.py", "precision_bias_correction.py",
    "__init__.py",
)


def task_specification(index, *, pilot=False, validation_p=None):
    original = (pilot_source_spec if pilot else production_source_spec)(
        index, validation_p=validation_p,
    )
    namespace = PILOT_SEED_NAMESPACE if pilot else PRODUCTION_SEED_NAMESPACE
    seeds = np.random.SeedSequence(
        [SEED_MASTER, namespace, int(index), int(validation_p or 0)]
    ).generate_state(2)
    return {
        **original, "source_fit_seed": original["fit_seed"],
        "source_seed_namespace": original["seed_namespace"],
        "fit_seed": int(seeds[0]), "rescue_fit_seed": int(seeds[1]),
        "seed_master": SEED_MASTER, "seed_namespace": namespace,
        "data_reused": True, "new_dataset_generated": False,
        "source_study": "precision-validation-pilot-v1" if pilot else "precision-validation-production-v1",
        "study": "highdim-global-null-validation-v1",
    }


def plan_specifications(*, pilot=False):
    return [task_specification(i, pilot=pilot) for i in range(4 if pilot else 400)]


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_hash(array):
    return hashlib.sha256(np.asarray(array, dtype="<f8").tobytes(order="C")).hexdigest()


def _likelihood_tolerance(value):
    return max(1e-7, 64 * np.spacing(max(1., abs(float(value)))))


def _same_json(left, right):
    # Tuple/list equivalence is intentional for frozen JSON design specifications.
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def load_source(source_run_dir, spec):
    """Read and authenticate the specified dataset, ordinary fit and source code.

    Labels are checked as part of the archive, but are not returned to fitting
    or testing. The known null vector, rather than an inferred label alignment,
    identifies the tested component.
    """
    source_run_dir = Path(source_run_dir).resolve()
    task_dir = source_run_dir / "results" / f"task-{spec['task_index']:03d}"
    original_spec = (pilot_source_spec if spec["pilot_only"] else production_source_spec)(
        spec["task_index"], validation_p=spec["p"] if spec["validation_only"] else None,
    )
    source_files = {name: task_dir / name for name in ("result.json", "design.json", "full.json", "data.npz")}
    hashes_before = {name: _sha256(path) for name, path in source_files.items()}
    source_result = json.loads(source_files["result.json"].read_text())
    source_design = json.loads(source_files["design.json"].read_text())
    saved_full = json.loads(source_files["full.json"].read_text())
    for label, document in (("result", source_result), ("design", source_design)):
        for key, expected in original_spec.items():
            if key not in document or not _same_json(document[key], expected):
                raise ValueError(f"source_{label}_specification_mismatch:{key}")
    if source_result.get("status") != "completed" or not saved_full.get("success"):
        raise ValueError("source_task_or_saved_full_not_valid")
    if not _same_json(source_result.get("full"), saved_full):
        raise ValueError("source_full_json_disagrees_with_result")
    source_hashes = source_result.get("source_sha256", {})
    if not source_hashes or not _same_json(source_design.get("source_sha256"), source_hashes):
        raise ValueError("source_design_result_code_hash_mismatch")
    for name, expected in source_hashes.items():
        if Path(name).name != name or name not in ENGINE_SOURCES:
            raise ValueError(f"unrecognised_source_file:{name}")
        original_path = source_run_dir / "source" / "revision" / name
        if _sha256(original_path) != expected:
            raise ValueError(f"original_source_code_hash_mismatch:{name}")
        if _sha256(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"current_engine_differs_from_source:{name}")
    for name in ("highdim_fitting.py", "highdim_information.py", "highdim_worker.py"):
        if name not in source_hashes:
            raise ValueError(f"missing_source_engine_hash:{name}")
    with np.load(source_files["data.npz"], allow_pickle=False) as archive:
        X = np.array(archive["X"], dtype=float, copy=True)
        true_pi = np.array(archive["pi"], dtype=float, copy=True)
        true_alpha = np.array(archive["alpha"], dtype=float, copy=True)
        labels = np.array(archive["labels"], copy=True)
    validate(X, true_pi, true_alpha)
    if X.shape != (spec["N"], spec["p"]):
        raise ValueError("source_data_dimension_mismatch")
    if labels.shape != (spec["N"],) or not np.all(np.isin(labels, (0, 1))):
        raise ValueError("source_label_archive_invalid")
    X_hash = _array_hash(X)
    if X_hash != source_result.get("data_sha256"):
        raise ValueError("source_data_X_sha256_mismatch")
    expected_pi, expected_alpha, _ = well_separated_parameters(spec["p"], *spec["shape_pair"])
    for name, actual, expected in (("pi", true_pi, expected_pi), ("alpha", true_alpha, expected_alpha)):
        if not np.array_equal(actual, expected) or not np.array_equal(actual, source_result[f"generating_{name}"]):
            raise ValueError(f"source_generating_{name}_mismatch")
    if hashes_before != {name: _sha256(path) for name, path in source_files.items()}:
        raise ValueError("source_files_changed_during_read")
    provenance = {
        "source_run_dir": str(source_run_dir), "source_task_dir": str(task_dir),
        "source_files_sha256": hashes_before, "source_code_sha256": source_hashes,
        "source_data_seed": original_spec["data_seed"], "source_fit_seed": original_spec["fit_seed"],
        "data_sha256": X_hash, "saved_full_pi_sha256": _array_hash(saved_full["pi"]),
        "saved_full_alpha_sha256": _array_hash(saved_full["alpha"]),
        "source_environment": source_result.get("environment"),
        "source_saved_full_success": saved_full["success"],
        "source_saved_full_log_likelihood": saved_full["log_likelihood"],
        "ordinary_estimate_only": True, "scalar_precision_correction_used": False,
        "read_only_source": True,
    }
    return X, true_alpha[0].copy(), saved_full, provenance


def restore_full(X, saved_full):
    """Recompute exact likelihood, ordinary Louis information and score checks."""
    pi, alpha = np.asarray(saved_full["pi"], dtype=float), np.asarray(saved_full["alpha"], dtype=float)
    info = StructuredInformation(X, pi, alpha)
    difference = info.log_likelihood - float(saved_full["log_likelihood"])
    tolerance = _likelihood_tolerance(saved_full["log_likelihood"])
    if not np.isfinite(difference) or abs(difference) > tolerance:
        raise ValueError("saved_full_likelihood_not_reproduced")
    norm = float(np.sqrt(info.quadratic_score()))
    if not np.isfinite(norm) or norm > GRADIENT_TOLERANCE or _boundary(pi, alpha, None):
        raise ValueError("saved_full_does_not_pass_ordinary_score_or_boundary_check")
    model = PilotFit(pi.copy(), alpha.copy(), info.log_likelihood, True, "ok", norm, [], info)
    diagnostics = {
        "saved_log_likelihood": float(saved_full["log_likelihood"]),
        "recomputed_log_likelihood": info.log_likelihood,
        "log_likelihood_difference": difference, "log_likelihood_tolerance": tolerance,
        "saved_gradient_norm": saved_full.get("gradient_norm"),
        "recomputed_gradient_norm": norm, "gradient_tolerance": GRADIENT_TOLERANCE,
        "information_reciprocal_condition": float(info.reciprocal_condition),
        "parameters_unchanged": True, "optimisation_performed": False,
    }
    return model, diagnostics


def _restricted_feasible_check(X, full, null, fixed_alpha):
    """Do not accept a null solution below either saved-full null projection."""
    logx = np.log(X)
    feasible = []
    for permutation in ((0, 1), (1, 0)):
        pi, alpha = full.pi[list(permutation)].copy(), full.alpha[list(permutation)].copy()
        alpha[0] = fixed_alpha
        feasible.append(terms_from_logx(logx, pi, alpha)[0])
    tolerance = _likelihood_tolerance(max(feasible))
    reason = None
    if not np.array_equal(null.alpha[0], fixed_alpha):
        reason = "restricted_fixed_shape_not_preserved"
    elif not np.isfinite(null.log_likelihood) or null.log_likelihood < max(feasible) - tolerance:
        reason = "restricted_below_saved_full_feasible_projection"
    if reason:
        null = replace(null, success=False, reason=reason)
    return null, {"projection_log_likelihoods": feasible, "tolerance": tolerance, "passed": reason is None}


def select_full_after_null(X, saved, null, *, rescue_seed, callbacks=None):
    """One predeclared rescue only when a feasible null point disproves the full fit.

    The immutable saved fit remains available for audit. An unresolved higher
    feasible likelihood invalidates the full-fit-dependent inference; no failed
    candidate is silently replaced by a lower converged one.
    """
    tolerance = _likelihood_tolerance(saved.log_likelihood)
    trigger = bool(np.isfinite(null.log_likelihood) and null.log_likelihood > saved.log_likelihood + tolerance)
    diagnostic = {
        "triggered": trigger, "tolerance": tolerance,
        "saved_full_log_likelihood": saved.log_likelihood,
        "restricted_log_likelihood": null.log_likelihood,
        "rule": "one unrestricted start at restricted point only if it exceeds saved full beyond tolerance",
        "selected_full": "saved_full",
    }
    if not trigger:
        return saved, None, diagnostic
    warm = fit(X, seed=rescue_seed, n_starts=1, initial=(null.pi, null.alpha), **(callbacks or {}))
    diagnostic["rescue_log_likelihood"] = warm.log_likelihood
    diagnostic["rescue_success"] = warm.success
    target = max(saved.log_likelihood, null.log_likelihood)
    if warm.success and np.isfinite(warm.log_likelihood) and warm.log_likelihood >= target - tolerance:
        diagnostic["selected_full"] = "unrestricted_null_warm_rescue"
        return warm, warm, diagnostic
    diagnostic["selected_full"] = "invalid_saved_full_known_higher_feasible_point"
    invalid = replace(saved, success=False, reason="saved_full_below_known_feasible_restricted_point")
    return invalid, warm, diagnostic


def decorated_tests(X, full, null, fixed_alpha):
    try:
        results = global_tests(X, full, null, fixed_alpha)
    except TimeoutError:
        raise
    except Exception as exc:
        results = {name: {"valid": False, "reason": f"{type(exc).__name__}: {exc}"} for name in TEST_NAMES}
    for name in TEST_NAMES:
        row = results[name]
        row.update(df=len(fixed_alpha), primary=name in ("LRT", "Wald"), secondary=name == "Score")
        if row.get("valid"):
            if not np.isfinite(row["statistic"]) or not 0 <= row["pvalue"] <= 1:
                row.update(valid=False, reason="nonfinite_test_statistic_or_pvalue")
            else:
                row["statistic_over_df"] = row["statistic"] / len(fixed_alpha)
                row["chi_square_percentile"] = float(chi2.cdf(row["statistic"], len(fixed_alpha)))
        for level in LEVELS:
            row[f"reject_{level:.2f}"] = bool(row["pvalue"] < level) if row["valid"] else None
    return results


def run_task(index, source_run_dir, output_root, *, pilot=False, max_seconds=None, validation_p=None):
    spec = task_specification(index, pilot=pilot, validation_p=validation_p)
    cap = PILOT_MAX_SECONDS if pilot else MAX_SECONDS
    max_seconds = cap if max_seconds is None else max_seconds
    if not np.isfinite(max_seconds) or not 1 <= max_seconds <= cap:
        raise ValueError(f"Application deadline must be in 1..{cap} seconds")
    if validation_p is None:
        _check_allocation(index)
    source_run_dir, output_root = Path(source_run_dir).resolve(), Path(output_root).resolve()
    if output_root.is_relative_to(source_run_dir) or source_run_dir.is_relative_to(output_root):
        raise ValueError("New output must be separate from the immutable source run")
    output = output_root / f"task-{index:03d}"
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    record = {
        **spec, "status": "running", "started_UTC": datetime.now(timezone.utc).isoformat(),
        "source_run_dir": str(source_run_dir),
        "source_sha256": {name: _sha256(Path(__file__).with_name(name))
                          for name in (*ENGINE_SOURCES, Path(__file__).name)},
        "environment": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                        "SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID"),
                        "SLURM_ARRAY_TASK_ID": os.environ.get("SLURM_ARRAY_TASK_ID")},
        "settings": {"starts_restricted": 4, "full_saved_fit_reused": True,
                     "unrestricted_rescue_starts_if_needed": 1, "gradient_tolerance": GRADIENT_TOLERANCE,
                     "application_deadline_seconds": max_seconds,
                     "restricted_start_rule": "both saved-full projections; both orientations of one new data-derived start",
                     "precision_correction_in_global_tests": False},
        "global_null": "One component equals generating alpha_1; other component and mixing weights are unrestricted nuisance parameters.",
        "primary_tests": ["LRT", "Wald"], "secondary_tests": ["Score"],
        "primary_level": .05, "reported_levels": LEVELS,
        "chi_square_df": spec["p"],
        "chi_square_critical_values": {f"{level:.2f}": float(chi2.isf(level, spec["p"])) for level in LEVELS},
        "scope": "Null calibration on fixed reused validation datasets; pilots excluded. Outcomes never gate production or trigger tuning.",
    }
    _atomic(output / "design.json", record, exclusive=True)

    def progress(stage):
        _atomic(output / "progress.json", {"stage": stage, "elapsed_seconds": time.perf_counter() - started,
                                          "UTC": datetime.now(timezone.utc).isoformat()})

    def callbacks(stage):
        return {"on_start": lambda i, seed: progress(f"{stage}:start-{i}:seed-{seed}"),
                "on_finish": lambda r: _atomic(output / f"{stage}-start-{r['start_index']:02d}.json", r, exclusive=True)}

    try:
        with deadline(max_seconds):
            progress("verify_source_inputs")
            X, fixed_alpha, saved_record, provenance = load_source(source_run_dir, spec)
            record["input_provenance"] = provenance
            record["data_sha256"] = provenance["data_sha256"]
            record["fixed_null_alpha"] = fixed_alpha
            progress("recompute_saved_full_likelihood_information")
            saved, diagnostics = restore_full(X, saved_record)
            record["saved_full_revalidation"] = diagnostics
            _atomic(output / "revalidated_saved_full.json", _fit_record(saved), exclusive=True)
            progress("restricted_fit")
            null = fit(X, seed=spec["fit_seed"], fixed_alpha=fixed_alpha, n_starts=4,
                       initial=(saved.pi, saved.alpha), **callbacks("restricted"))
            null, feasible_check = _restricted_feasible_check(X, saved, null, fixed_alpha)
            record["restricted_feasible_check"] = feasible_check
            record["restricted"] = _fit_record(null)
            _atomic(output / "restricted.json", record["restricted"], exclusive=True)
            progress("check_full_against_restricted")
            full, rescue, rescue_check = select_full_after_null(
                X, saved, null, rescue_seed=spec["rescue_fit_seed"], callbacks=callbacks("null-warm-rescue"),
            )
            record["full_selection"] = rescue_check
            if rescue is not None:
                _atomic(output / "unrestricted_rescue.json", _fit_record(rescue), exclusive=True)
            record["full"] = _fit_record(full)
            progress("global_tests")
            record["tests"] = decorated_tests(X, full, null, fixed_alpha)
            if rescue_check["triggered"]:
                record["saved_full_tests_diagnostic_only"] = decorated_tests(X, saved, null, fixed_alpha)
                record["saved_full_tests_diagnostic_only"]["interpretation"] = "Saved full failed the feasible-likelihood check; these are audit diagnostics, not valid full-fit calibration results."
            record["numerical_valid"] = bool(full.success and null.success and all(record["tests"][name]["valid"] for name in TEST_NAMES))
            record["status"] = "completed"
    except Exception as exc:
        record.update(status="timed_out" if isinstance(exc, TimeoutError) else "failed",
                      numerical_valid=False, error=f"{type(exc).__name__}: {exc}")
    record.update(elapsed_seconds=time.perf_counter() - started,
                  peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.,
                  finished_UTC=datetime.now(timezone.utc).isoformat())
    _atomic(output / "result.json", record, exclusive=True)
    progress(record["status"])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument("--source-run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--validation-p", type=int, choices=(3, 5, 20))
    args = parser.parse_args()
    result = run_task(args.task_index, args.source_run_dir, args.output_dir, pilot=args.pilot,
                      max_seconds=args.max_seconds, validation_p=args.validation_p)
    print(json.dumps({key: result[key] for key in ("task_index", "status", "numerical_valid", "elapsed_seconds", "peak_RSS_MiB")}))
    return int(result["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
