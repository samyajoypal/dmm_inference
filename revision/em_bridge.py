"""Preserve historical meanprecision fits and diagnose them independently.

The shared fmvmm checkout is read, never patched. The historical implementation
uses fixed internal seeds, resets NumPy's global RNG, and has a relative-
likelihood stopping rule. This adapter restores caller RNG state, records that
behaviour, and separately checks stationarity. It is intended for serial use
inside process workers, not threads. An EM return is not a convergence claim.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from functools import lru_cache
import hashlib
import importlib
import io
import json
from pathlib import Path
import signal
import threading
import time
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment

from .fitting import fit_reference
from .inference import covariance_from_information
from .likelihood import evaluate, validate_data, validate_parameters
from .records import REPOSITORY, create_run, write_json


@lru_cache(maxsize=1)
def historical_source_metadata():
    """Require the captured historical source, not a similarly named package."""
    manifest_path = REPOSITORY / "revision/provenance/submission_manifest.json"
    manifest = json.loads(manifest_path.read_text())["historical_source"]
    preserved_root = Path(manifest["root"]).resolve()
    source_root = None
    paths = {}
    for module_name in ("fmvmm.mixtures.DMM_Soft", "fmvmm.mixtures._base",
                        "fmvmm.utils.utils_dmm"):
        module = importlib.import_module(module_name)
        path = Path(module.__file__).resolve()
        active_root = path.parents[2]
        if source_root is not None and source_root != active_root:
            raise ValueError("fmvmm modules come from different source roots")
        source_root = active_root
        relative = path.relative_to(source_root).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != manifest["files"][relative]["sha256"]:
            raise ValueError(f"Historical fmvmm source differs from the preserved baseline: {relative}")
        paths[relative] = digest
    # Detached campaigns may import an immutable copy of the historical package.
    # Verify every package source byte, not its absolute checkout location.
    for relative, baseline in manifest["files"].items():
        if relative.startswith("fmvmm/"):
            digest = hashlib.sha256((source_root / relative).read_bytes()).hexdigest()
            if digest != baseline["sha256"]:
                raise ValueError(f"Historical package snapshot differs from baseline: {relative}")
            paths[relative] = digest
    return {"source_root": str(source_root), "preserved_source_root": str(preserved_root),
            "git_commit": manifest["git_commit"],
            "source_sha256": paths,
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()}


@contextmanager
def _deadline(seconds):
    if threading.current_thread() is not threading.main_thread():
        raise ValueError("Historical EM must run serially in a process worker, not in threads")
    previous = signal.getsignal(signal.SIGALRM)
    outer_remaining, outer_interval = signal.getitimer(signal.ITIMER_REAL)
    if outer_remaining > 0 and not callable(previous):
        raise ValueError("A nested process deadline requires a callable outer alarm handler")
    outer_first = outer_remaining > 0 and outer_remaining <= seconds
    elapsed_start = time.monotonic()
    outer_dispatched = False

    def expired(signum, frame):
        nonlocal outer_dispatched
        if outer_first:
            outer_dispatched = True
            previous(signum, frame)
            raise TimeoutError("Outer process deadline handler returned without raising")
        raise TimeoutError(f"Historical meanprecision fit exceeded {seconds:g} seconds")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, min(seconds, outer_remaining) if outer_remaining > 0 else seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if outer_remaining > 0 and not outer_dispatched:
            # Preserve the outer task's wall-clock budget. Do not restart it.
            remaining = max(outer_remaining - (time.monotonic() - elapsed_start), 1e-6)
            signal.setitimer(signal.ITIMER_REAL, remaining, outer_interval)


def _run_historical(X, K, max_iter, tol):
    # This is the exact original wrapper, including post-M-step weight sorting.
    from sim_dmm.fit import fit_soft_dmm
    return fit_soft_dmm(X, K, max_iter=max_iter, tol=tol, init="kmeans",
                        method="meanprecision", canonical_sort="pi", verbose=False)


def fit_historical_meanprecision(X, K, *, max_iter=200, tol=1e-6, seed=None,
                                timeout_seconds=120.0, gradient_tolerance=1e-5):
    """Return historical parameters plus independent numerical diagnostics.

    ``status == 'completed'`` means the library returned finite parameters and
    likelihoods. ``stationary`` additionally requires positive-definite
    information and a sufficiently small information-standardised full score.
    Failed/timed-out attempts retain an explicit reason. Historical parameters
    are never polished or replaced inside this function.
    """
    X = validate_data(X, K)
    if X.shape[1] > 20 or K > 5:
        raise ValueError("Historical simulation bridge is limited to p <= 20 and K <= 5")
    if (isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, (int, np.integer))
            or not 2 <= max_iter <= 1000):
        raise ValueError("max_iter must be an integer between 2 and 1000")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    if not np.isfinite(gradient_tolerance) or gradient_tolerance <= 0:
        raise ValueError("gradient_tolerance must be positive and finite")
    if not np.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 600:
        raise ValueError("timeout_seconds must lie in (0, 600]")
    if seed is not None and (isinstance(seed, (bool, np.bool_))
                             or not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError("seed must be a nonnegative integer or None")
    record = {"status": "failed", "stationary": False,
              "settings": {"method": "meanprecision", "initialization": "kmeans",
                           "max_iter": max_iter, "tol": tol, "canonical_sort": "pi",
                           "internal_global_seed": 0, "internal_kmeans_random_state": 1,
                           "requested_seed": seed,
                           "seed_note": "Historical fitter hard-codes seeds 0/1; requested seed does not change it",
                           "timeout_seconds": timeout_seconds,
                           "gradient_tolerance": gradient_tolerance},
              "source": historical_source_metadata()}
    started = time.perf_counter()
    state = np.random.get_state()
    stdout, stderr = io.StringIO(), io.StringIO()
    caught = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with redirect_stdout(stdout), redirect_stderr(stderr), _deadline(timeout_seconds):
                model = _run_historical(X, K, max_iter, tol)
        pi, alpha = validate_parameters(*model.get_params())
        pi, alpha = pi.copy(), alpha.copy()
        if alpha.shape != (K, X.shape[1]):
            raise ValueError("Historical EM returned parameters with unexpected dimensions")
        evaluation = evaluate(X, pi, alpha)
        if (not np.isfinite(evaluation.log_likelihood)
                or not np.all(np.isfinite(evaluation.score))
                or not np.all(np.isfinite(evaluation.information))):
            raise ValueError("Independent evaluation produced nonfinite derivatives or likelihood")
        trace = np.asarray(model.log_likelihoods, dtype=float)
        reported_ll = float(model.log_likelihood_new)
        if not np.all(np.isfinite(trace)) or not np.isfinite(reported_ll):
            raise ValueError("Historical EM returned a nonfinite likelihood trace")
        gradient_norm, diagnostic_reason = None, "information_not_positive_definite"
        try:
            covariance = covariance_from_information(evaluation.information)
            quadratic = float(evaluation.score @ covariance @ evaluation.score)
            if not np.isfinite(quadratic) or quadratic < 0:
                raise ValueError("Nonfinite score norm")
            gradient_norm = float(np.sqrt(quadratic))
            diagnostic_reason = ("ok" if gradient_norm <= gradient_tolerance
                                 else "full_score_exceeds_tolerance")
        except ValueError:
            gradient_norm = None
        final_change = float(abs(trace[-1] - trace[-2])) if len(trace) >= 2 else None
        relative_change = (final_change / abs(float(trace[-2]))
                           if len(trace) >= 2 and trace[-2] != 0 else None)
        if relative_change is not None and not np.isfinite(relative_change):
            relative_change = None
        record.update({
            "status": "completed", "pi": pi, "alpha": alpha,
            "initial_pi": np.asarray(model.pi_not), "initial_alpha": np.asarray(model.alpha_not),
            "log_likelihood": evaluation.log_likelihood,
            "historical_reported_log_likelihood": reported_ll,
            "likelihood_recalculation_difference": evaluation.log_likelihood - reported_ll,
            "log_likelihood_trace": trace, "n_em_updates": max(0, len(trace) - 1),
            "hit_iteration_cap": bool(len(trace) >= max_iter),
            "relative_last_likelihood_change": relative_change,
            "log_likelihood_decreases_above_1e_minus_8": int(np.sum(np.diff(trace) < -1e-8)),
            "score": evaluation.score, "information": evaluation.information,
            "information_min_eigenvalue": float(np.linalg.eigvalsh(evaluation.information)[0]),
            "gradient_norm": gradient_norm, "stationary": diagnostic_reason == "ok",
            "diagnostic_reason": diagnostic_reason,
        })
    except Exception as exc:
        record.update({"status": "timed_out" if isinstance(exc, TimeoutError) else "failed",
                       "error": f"{type(exc).__name__}: {exc}"})
    finally:
        np.random.set_state(state)
        record["elapsed_seconds"] = time.perf_counter() - started
        record["stdout"] = stdout.getvalue()
        record["stderr"] = stderr.getvalue()
        record["warnings"] = dict(Counter(f"{w.category.__name__}: {w.message}" for w in caught))
    return record


def compare_reference(X, K, *, reference_seed=20261125, n_starts=5,
                      max_iter=1000, timeout_seconds=120.0):
    """Compare EM, one-start polishing, and independent data-driven multistart."""
    historical = fit_historical_meanprecision(X, K, timeout_seconds=timeout_seconds)
    result = {"historical": historical, "comparison_available": False}
    if historical["status"] != "completed":
        return result
    initial = (historical["pi"], historical["alpha"])
    polish = fit_reference(X, K, initial=initial, seed=reference_seed,
                           n_starts=1, max_iter=max_iter)
    independent = fit_reference(X, K, seed=reference_seed,
                                n_starts=n_starts, max_iter=max_iter)
    result.update({"polished_from_em": polish, "independent_reference": independent})
    for label, fit in (("polished_from_em", polish), ("independent_reference", independent)):
        costs = np.linalg.norm(historical["alpha"][:, None] - fit.alpha[None, :], axis=2)
        rows, columns = linear_sum_assignment(costs)
        permutation = columns[np.argsort(rows)]
        result[label + "_comparison"] = {
            "success": fit.success,
            "log_likelihood_gain_over_em": fit.log_likelihood - historical["log_likelihood"],
            "max_absolute_alpha_change": float(np.max(np.abs(fit.alpha[permutation] - historical["alpha"]))),
            "max_absolute_pi_change": float(np.max(np.abs(fit.pi[permutation] - historical["pi"]))),
            "reference_permutation_to_em": permutation,
        }
    result["comparison_available"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    output = create_run("em-bridge", args.run_id)
    from sim_dmm.scenarios import make_scenarios
    from .archive_impact import historical_sample
    from .hypotheses import sample_mixture
    from .run_validation import FIXTURES
    cases = []
    for index, scenario in enumerate(make_scenarios(N=500)[:2], 1):
        seed = scenario.seed + 10000
        cases.append((f"S{index}-n500", historical_sample(500, scenario.pi, scenario.alpha, seed), scenario.K))
    for hypothesis in ("T3", "T4"):
        pi, alpha = (np.asarray(value) for value in FIXTURES[hypothesis])
        X, _ = sample_mixture(200, pi, alpha, seed=132)
        cases.append((f"{hypothesis}-n200", X, 2))
    write_json(output / "configuration.json", {
        "purpose": "Bounded historical-EM/reference bridge; not a calibration experiment",
        "cases": [{"name": name, "N": len(X), "p": X.shape[1], "K": K,
                   "data_sha256": hashlib.sha256(X.astype("<f8").tobytes()).hexdigest()}
                  for name, X, K in cases],
        "reference_seed": 20261125, "reference_starts": 5,
        "em_settings": {"max_iter": 200, "tol": 1e-6, "method": "meanprecision"},
    })
    summary = []
    for name, X, K in cases:
        comparison = compare_reference(X, K)
        write_json(output / (name + ".json"), comparison)
        summary.append({"name": name, "historical_status": comparison["historical"]["status"],
                        "historical_stationary": comparison["historical"]["stationary"],
                        **{key: comparison[key] for key in comparison if key.endswith("_comparison")}})
        print(name, summary[-1], flush=True)
    write_json(output / "summary.json", {"cases": summary})
    write_json(output / "status.json", {"status": "completed"})
    print(output)


if __name__ == "__main__":
    main()
