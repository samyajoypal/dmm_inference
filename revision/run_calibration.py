"""Bounded null-calibration pilot for the independent reference implementation.

This is a fixed-K, p=3 pilot, not a replacement for the historical simulation
campaign. Fits use only data-derived initial values (plus the fitted null as a
full-model start). The generating parameters are never optimisation starts.
Every attempted dataset is retained, and each test has its own denominator.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.stats import norm

from .fitting import fit_pair
from .hypotheses import linear_constraint, sample_mixture
from .inference import covariance_from_information, likelihood_ratio_test, score_test, wald_test
from .likelihood import theta_from_parameters
from .records import create_run, write_json
from .run_validation import FIXTURES


TESTS = ("score", "wald", "lrt")
LEVELS = (.01, .05, .10)
HYPOTHESES = tuple(FIXTURES)
HIGHER_LIKELIHOOD_TOLERANCE = 1e-6


@dataclass(frozen=True)
class PilotConfig:
    sample_sizes: tuple = (200, 500)
    hypotheses: tuple = HYPOTHESES
    replicates: int = 100
    n_starts: int = 5
    max_iter: int = 1000
    master_seed: int = 20261125

    def __post_init__(self):
        for name, lower, upper in (("replicates", 1, 200), ("n_starts", 2, 10),
                                   ("max_iter", 1, 1500), ("master_seed", 0, 2**32 - 1)):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer in [{lower}, {upper}].")
        if (not self.sample_sizes or len(set(self.sample_sizes)) != len(self.sample_sizes)
                or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer))
                       or n not in (200, 500) for n in self.sample_sizes)):
            raise ValueError("sample_sizes must be distinct members of (200, 500).")
        if (not self.hypotheses or len(set(self.hypotheses)) != len(self.hypotheses)
                or any(h not in HYPOTHESES for h in self.hypotheses)):
            raise ValueError("hypotheses must be distinct members of T1, T2, T3, T4.")

    def record(self):
        result = asdict(self)
        result.update({
            "K": 2, "p": 3, "component": 0, "gradient_tolerance": 1e-5,
            "significance_levels": LEVELS, "monte_carlo_interval": "Wilson 95% (valid tests only)",
            "higher_failed_start_log_likelihood_tolerance": HIGHER_LIKELIHOOD_TOLERANCE,
            "initial_values": "Seeded CLR Lloyd starts; full model also starts at the fitted null; no oracle starts",
            "label_handling": "Full model matched to the fitted null after optimisation; no truth used for matching. For T3/T4 component 0 is the restricted slot in the selected null, with starts exploring assignments. This is a local unique-null-component pilot, not a permanently externally labelled component test.",
            "generating_parameters": {h: {"pi": FIXTURES[h][0], "alpha": FIXTURES[h][1]}
                                      for h in self.hypotheses},
            "replicate_seed_rule": "SeedSequence([master_seed, T index 0..3, n, replicate index]).spawn(2), uint32 seeds",
            "data_hash_rule": "SHA256 of C-order little-endian float64 X bytes; shape is (n,3)",
            "interpretation": "Small null pilot for a local reference optimiser; not final publication evidence or a global-MLE claim",
        })
        return result


def replicate_seeds(master_seed, hypothesis, n, replicate):
    """Stable across cell subsets, loop order, and larger replicate counts."""
    streams = np.random.SeedSequence([master_seed, HYPOTHESES.index(hypothesis), n, replicate]).spawn(2)
    return tuple(int(stream.generate_state(1)[0]) for stream in streams)


def wilson_interval(successes, total):
    """Monte Carlo uncertainty for a binomial proportion; None if no valid tests."""
    if (isinstance(total, bool) or isinstance(successes, bool)
            or not isinstance(total, (int, np.integer)) or not isinstance(successes, (int, np.integer))
            or total < 0 or not 0 <= successes <= total):
        raise ValueError("Counts must be integers with 0 <= successes <= total.")
    if total == 0:
        return None
    z = float(norm.ppf(.975))
    rate = successes / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    half_width = z * np.sqrt(rate * (1 - rate) / total + z * z / (4 * total**2)) / denominator
    return [max(0., float(centre - half_width)), min(1., float(centre + half_width))]


def summarise_cell(records):
    """Keep invalid results distinct from nonrejections and from other tests."""
    attempted = len(records)
    if not attempted:
        raise ValueError("Cannot summarise a cell with no attempts.")
    summary = {"attempted": attempted, "tests": {}, "fit_diagnostics": {}}
    for label in ("null", "full"):
        fits = [record[label] for record in records if label in record]
        summary["fit_diagnostics"][label] = {
            "recorded": len(fits), "selected_fit_success": sum(bool(fit["success"]) for fit in fits),
            "unresolved_higher_likelihood_start": sum(bool(fit["unresolved_higher_likelihood_start"]) for fit in fits),
        }
    for test in TESTS:
        valid, failures = [], Counter()
        for record in records:
            result = record["tests"][test]
            if result["valid"]:
                pvalue = result["pvalue"]
                if not np.isfinite(pvalue) or not 0 <= pvalue <= 1:
                    raise ValueError("A valid test must have a finite p-value in [0, 1].")
                valid.append(pvalue)
            else:
                failures[result["reason"]] += 1
        count, invalid = len(valid), attempted - len(valid)
        by_level = {}
        for level in LEVELS:
            rejected = int(np.count_nonzero(np.asarray(valid) < level))
            by_level[str(level)] = {
                "rejections": rejected,
                "valid_only_rate": rejected / count if count else None,
                "wilson_95_interval_valid_only": wilson_interval(rejected, count),
                "all_attempts_rejection_bounds": [rejected / attempted, (rejected + invalid) / attempted],
            }
        summary["tests"][test] = {
            "valid": count, "invalid": invalid, "invalid_fraction": invalid / attempted,
            "failure_reasons": dict(sorted(failures.items())), "levels": by_level,
        }
    return summary


def _fit_record(fit):
    eigenvalues = np.linalg.eigvalsh(fit.information)
    condition = float(np.linalg.cond(fit.information))
    higher_failed = [row for row in fit.start_records
                     if not row["success"] and row["log_likelihood"] > fit.log_likelihood + HIGHER_LIKELIHOOD_TOLERANCE]
    return {
        "pi": fit.pi, "alpha": fit.alpha, "log_likelihood": fit.log_likelihood,
        "score": fit.score, "information": fit.information,
        "success": fit.success, "gradient_norm": fit.gradient_norm,
        "transformed_gradient_norm": fit.transformed_gradient_norm,
        "constraint_residual": fit.constraint_residual, "boundary_hit": fit.boundary_hit,
        "n_iter": fit.n_iter, "message": fit.message, "diagnostic_reason": fit.diagnostic_reason,
        "label_permutation": fit.label_permutation, "start_records": fit.start_records,
        "information_eigenvalues": eigenvalues,
        "information_condition_number": condition if np.isfinite(condition) else None,
        "failed_starts_with_higher_likelihood": len(higher_failed),
        "unresolved_higher_likelihood_start": bool(higher_failed),
        "maximum_failed_likelihood_excess": max((row["log_likelihood"] - fit.log_likelihood
                                                   for row in higher_failed), default=0.),
    }


def _invalid(reason, detail=None):
    return {"valid": False, "reason": reason, "detail": detail}


def _evaluate_tests(null, full, constraint, hypothesis):
    """Evaluate tests independently, requiring each test's own prerequisites."""
    results = {}
    feasible = np.max(np.abs(constraint.residual(null.theta))) <= 1e-8
    unresolved = {label: any(not row["success"] and row["log_likelihood"] > fit.log_likelihood + HIGHER_LIKELIHOOD_TOLERANCE
                             for row in fit.start_records)
                  for label, fit in (("null", null), ("full", full))}
    for test in TESTS:
        needs_null = test in ("score", "lrt") or (test == "wald" and hypothesis in ("T3", "T4"))
        if needs_null and not null.success:
            results[test] = _invalid("null_fit_failed", null.diagnostic_reason)
            continue
        if needs_null and not feasible:
            results[test] = _invalid("null_constraint_violation")
            continue
        if needs_null and unresolved["null"]:
            results[test] = _invalid("null_unresolved_higher_likelihood_start")
            continue
        if test in ("wald", "lrt") and not full.success:
            results[test] = _invalid("full_fit_failed", full.diagnostic_reason)
            continue
        if test in ("wald", "lrt") and unresolved["full"]:
            results[test] = _invalid("full_unresolved_higher_likelihood_start")
            continue
        try:
            if test == "score":
                result = score_test(null.score, null.information, constraint.matrix)
            elif test == "wald":
                result = wald_test(full.theta, covariance_from_information(full.information),
                                   constraint.matrix, constraint.target)
            else:
                result = likelihood_ratio_test(full.log_likelihood, null.log_likelihood, constraint.df)
            results[test] = {"valid": True, **asdict(result)}
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            results[test] = _invalid("test_numerical_validation_failed", f"{type(exc).__name__}: {exc}")
    return results


def run_replicate(config, hypothesis, n, replicate):
    started = time.perf_counter()
    data_seed, fit_seed = replicate_seeds(config.master_seed, hypothesis, n, replicate)
    record = {"hypothesis": hypothesis, "n": n, "replicate": replicate,
              "data_seed": data_seed, "fit_seed": fit_seed}
    try:
        pi, alpha = (np.array(value, dtype=float) for value in FIXTURES[hypothesis])
        constraint = linear_constraint(2, 3, hypothesis, component=0)
        if np.max(np.abs(constraint.residual(theta_from_parameters(pi, alpha)))) > 1e-10:
            raise ValueError("Generating parameters do not satisfy the stated null.")
        X, _ = sample_mixture(n, pi, alpha, seed=data_seed)
        record["data_sha256"] = hashlib.sha256(X.astype("<f8").tobytes(order="C")).hexdigest()
        null, full = fit_pair(X, 2, hypothesis=hypothesis, component=0, initial=None,
                              seed=fit_seed, n_starts=config.n_starts,
                              max_iter=config.max_iter, gradient_tolerance=1e-5)
        record.update({"null": _fit_record(null), "full": _fit_record(full),
                       "tests": _evaluate_tests(null, full, constraint, hypothesis)})
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        record.update({"exception": reason,
                       "tests": {test: _invalid("replicate_exception", reason) for test in TESTS}})
    record["elapsed_seconds"] = time.perf_counter() - started
    return record


def run_pilot(output: Path, config: PilotConfig, *, progress=True):
    """Write the design before fitting; append exclusive per-replicate records."""
    output = Path(output)
    configuration = config.record()
    write_json(output / "configuration.json", configuration)
    started = time.perf_counter()
    summary = {
        "status": "completed", "configuration": configuration, "cells": [],
        "interpretation": [
            "Completion is not a calibration pass/fail decision.",
            "Rates and Wilson intervals condition on the tests having valid p-values.",
            "Invalid p-values are not nonrejections; bounds allow every invalid attempt either outcome.",
            "Finite multistart searches locate local optima, not guaranteed global MLEs.",
            "These small experiments do not establish high-dimensional or post-selection validity.",
        ],
    }
    for hypothesis in config.hypotheses:
        for n in config.sample_sizes:
            cell_path = output / f"{hypothesis}-n{n}"
            cell_path.mkdir(exist_ok=False)
            records = []
            for replicate in range(config.replicates):
                record = run_replicate(config, hypothesis, n, replicate)
                write_json(cell_path / f"replicate-{replicate:04d}.json", record)
                records.append(record)
                if progress and ((replicate + 1) % 10 == 0 or replicate + 1 == config.replicates):
                    print(f"{hypothesis} n={n}: {replicate + 1}/{config.replicates} attempts recorded", flush=True)
            cell = {"hypothesis": hypothesis, "n": n, **summarise_cell(records)}
            summary["cells"].append(cell)
            write_json(cell_path / "summary.json", cell)
    summary["total_attempted"] = sum(cell["attempted"] for cell in summary["cells"])
    summary["elapsed_seconds"] = time.perf_counter() - started
    write_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--sample-sizes", nargs="+", type=int, choices=(200, 500), default=[200, 500])
    parser.add_argument("--hypotheses", nargs="+", choices=HYPOTHESES, default=list(HYPOTHESES))
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--n-starts", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--master-seed", type=int, default=20261125)
    args = parser.parse_args(argv)
    try:
        config = PilotConfig(tuple(args.sample_sizes), tuple(args.hypotheses), args.replicates,
                             args.n_starts, args.max_iter, args.master_seed)
    except ValueError as exc:
        parser.error(str(exc))
    output = create_run("calibration", args.run_id)
    print(output, flush=True)
    try:
        summary = run_pilot(output, config)
    except BaseException as exc:
        write_json(output / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                            "error": f"{type(exc).__name__}: {exc}"})
        raise
    write_json(output / "status.json", {"status": "completed", "total_attempted": summary["total_attempted"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
