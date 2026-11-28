"""Run four small numerical checks, never real-data or calibration experiments.

Fixtures are fixed at n=240, p=3, K=2. Initial values include the known generating
parameters to check the numerical implementation, not to measure performance.
This command has no high-dimensional switch. It writes exclusively to a fresh
revision_runs directory and preserves every attempted fit and failure.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from .fitting import fit_pair
from .hypotheses import linear_constraint, sample_mixture
from .inference import covariance_from_information, likelihood_ratio_test, score_test, wald_test
from .likelihood import evaluate
from .records import create_run, write_json


FIXTURES = {
    "T1": ([.55, .45], [[12., 3., 2.], [2., 3., 12.]]),
    "T2": ([.50, .50], [[12., 3., 2.], [2., 3., 12.]]),
    "T3": ([.55, .45], [[3., 3., 3.], [14., 2., 2.]]),
    "T4": ([.55, .45], [[1., 1., 1.], [14., 2., 2.]]),
}


def compare_historical_fmvmm() -> dict:
    """Compare derivatives at fixed parameters; do not fit an fmvmm model."""
    from fmvmm.utils import utils_dmm

    pi = np.array([.3, .4, .3])
    alpha = np.array([[6., 2., 1.], [1., 3., 7.], [2., 6., 2.]])
    X, _ = sample_mixture(60, pi, alpha, seed=132)
    reference = evaluate(X, pi, alpha)
    original_info = utils_dmm.louis_info_full_unconstrained(pi, alpha, reference.responsibilities, X)
    original_score = np.sum([
        utils_dmm.score_vector_observation(pi, alpha, row, gamma)
        for row, gamma in zip(X, reference.responsibilities)
    ], axis=0)
    source = Path(utils_dmm.__file__).resolve()
    result = {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "max_abs_information_difference": float(np.max(np.abs(original_info - reference.information))),
              "max_abs_score_difference": float(np.max(np.abs(original_score - reference.score)))}
    result["passed"] = (result["max_abs_information_difference"] < 1e-6
                        and result["max_abs_score_difference"] < 1e-6)
    return result


def run_checks(output: Path, *, compare_fmvmm=False) -> dict:
    summary = {"purpose": "Numerical validation only; not coverage, size, or power evidence.",
               "configuration": {"n": 240, "K": 2, "p": 3, "data_seed": 132,
                                 "fit_seed": 41, "n_starts": 2, "max_iter": 600,
                                 "gradient_tolerance": 1e-5, "component": 0,
                                 "initial_values": "Known generating values for diagnostic fixtures only"},
               "checks": [], "passed": True}
    for hypothesis, (weights, shapes) in FIXTURES.items():
        started = time.perf_counter()
        record = {"hypothesis": hypothesis, "passed": False}
        try:
            pi, alpha = np.array(weights), np.array(shapes)
            X, _ = sample_mixture(240, pi, alpha, seed=132)
            null, full = fit_pair(X, 2, hypothesis=hypothesis, component=0,
                                  initial=(pi, alpha), seed=41, n_starts=2, max_iter=600)
            record.update({"generating_pi": pi, "generating_alpha": alpha, "null": null, "full": full})
            if not null.success or not full.success:
                raise ValueError("At least one fit failed numerical validation; no test p-values reported.")
            constraint = linear_constraint(2, 3, hypothesis, component=0)
            if np.max(np.abs(constraint.residual(null.theta))) > 1e-8:
                raise ValueError("Null estimate violates its stated constraints.")
            record["tests"] = {
                "score": score_test(null.score, null.information, constraint.matrix),
                "wald": wald_test(full.theta, covariance_from_information(full.information),
                                  constraint.matrix, constraint.target),
                "lrt": likelihood_ratio_test(full.log_likelihood, null.log_likelihood, constraint.df),
            }
            record["passed"] = True
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            summary["passed"] = False
        record["elapsed_seconds"] = time.perf_counter() - started
        write_json(output / f"{hypothesis}.json", record)
        summary["checks"].append({key: record[key] for key in ("hypothesis", "passed", "elapsed_seconds")})
    if compare_fmvmm:
        try:
            comparison = compare_historical_fmvmm()
        except Exception as exc:
            comparison = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        write_json(output / "historical_derivatives.json", comparison)
        summary["historical_derivatives_passed"] = comparison["passed"]
        summary["passed"] = summary["passed"] and comparison["passed"]
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--compare-historical-fmvmm", action="store_true")
    args = parser.parse_args()
    output = create_run("validation", args.run_id)
    try:
        summary = run_checks(output, compare_fmvmm=args.compare_historical_fmvmm)
    except Exception as exc:
        write_json(output / "status.json", {"status": "failed", "error": str(exc)})
        raise
    write_json(output / "status.json", {"status": "passed" if summary["passed"] else "failed"})
    print(output)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
