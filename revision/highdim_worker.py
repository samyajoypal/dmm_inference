"""Four-task Slurm pilot entry point; no production or replication switch.

python -m revision.highdim_worker --task-index 0 --output-dir /new/run/results
Add --design well-separated-v1 for the separately authorised stronger-cluster
pilot. The default original-constant-information design retains its old seeds.
Large-p execution requires a Slurm job allocation. The local validation option
can use only p=3,5,20. Every task creates its own exclusive directory, retains
all optimizer starts and writes progress plus an atomic final result.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import signal
import sys
import time

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, logit
from scipy.stats import chi2, norm

from .highdim_fitting import fit
from .highdim_information import StructuredInformation


DESIGNS = ("original-constant-information", "well-separated-v1")


def _default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _atomic(path, record, *, exclusive=False):
    path = Path(path)
    temporary = path.with_name(path.name+f".tmp-{os.getpid()}")
    with temporary.open("x") as handle:
        json.dump(record, handle, default=_default, allow_nan=False, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    if exclusive:
        os.link(temporary, path)
        temporary.unlink()
    else:
        os.replace(temporary, path)


@contextmanager
def deadline(seconds):
    previous = signal.getsignal(signal.SIGALRM)
    def expired(signum, frame):
        raise TimeoutError(f"Pilot task exceeded its {seconds:g}-second application deadline")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def generating_parameters(p, delta):
    # Odd p is used only in dense reference validation; the last v is zero.
    v = np.r_[np.ones(p//2), -np.ones(p//2), np.zeros(p%2)]
    alpha = 2*np.exp(np.outer([delta, -delta], v)/np.sqrt(p))
    return np.array([.5, .5]), alpha, v


def well_separated_parameters(p, low, high):
    """Fixed per-coordinate shape contrasts, with equal component precisions."""
    if p < 2 or not np.isfinite(low) or not np.isfinite(high) or not 0 < low < high:
        raise ValueError("Require p>=2 and finite positive low<high")
    v = np.r_[np.ones(p//2), -np.ones(p//2), np.zeros(p%2)]
    midpoint = (low+high)/2.
    alpha = midpoint+np.outer([1., -1.], v)*(high-low)/2.
    return np.array([.5, .5]), alpha, v


def task_specification(index, design):
    if isinstance(index, bool) or index not in range(4):
        raise ValueError("Only the four approved pilot tasks 0..3 exist")
    if design not in DESIGNS:
        raise ValueError(f"Design must be one of {DESIGNS}")
    p, delta = ((10000, .5), (10000, 1.5), (15000, .5), (15000, 1.5))[index]
    return {"p": p, "delta": delta if design == DESIGNS[0] else None,
            "shape_pair": None if design == DESIGNS[0] else ((2., 4.), (2., 6.))[index % 2],
            "seed_namespace": 41000 if design == DESIGNS[0] else 42000}


def generate(n, pi, alpha, seed):
    rng = np.random.default_rng(seed)
    labels = rng.choice(2, size=n, p=pi)
    X = np.empty((n, alpha.shape[1]))
    for k in range(2):
        X[labels == k] = rng.dirichlet(alpha[k], size=int(np.sum(labels == k)))
    if np.any(X <= 0):
        raise ValueError("Dirichlet generator produced a zero; no data clipping permitted")
    return X, labels


def alignment(reference_pi, reference_alpha, fitted_pi, fitted_alpha):
    """Mean squared log-shape distance plus squared mixing-weight distance."""
    cost = np.mean((np.log(reference_alpha)[:, None, :]-np.log(fitted_alpha)[None, :, :])**2, axis=2)
    cost += (reference_pi[:, None]-fitted_pi[None, :])**2
    rows, columns = linear_sum_assignment(cost)
    return columns[np.argsort(rows)], cost


def estimation_targets(model, true_pi, true_alpha, v):
    """Predeclared fixed-dimensional targets; covariance includes all nuisance."""
    permutation, cost = alignment(true_pi, true_alpha, model.pi, model.alpha)
    p = model.alpha.shape[1]
    q = 1+2*p
    indices = sorted(set([0, p//2-1, p//2, p-1]))
    labels, values, truths, jacobians, transforms = [], [], [], [], []
    def add(name, value, truth, jacobian, transform):
        labels.append(name); values.append(float(value)); truths.append(float(truth))
        jacobians.append(jacobian); transforms.append(transform)
    j = np.zeros(q)
    slot = int(permutation[0])
    j[0] = model.pi[0]*model.pi[1]*(1 if slot == 0 else -1)
    add("pi_1", model.pi[slot], true_pi[0], j, "logit")
    for k, slot in enumerate(permutation):
        a, truth_a = model.alpha[slot], true_alpha[k]
        tau, truth_tau = a.sum(), truth_a.sum()
        mu, truth_mu = a/tau, truth_a/truth_tau
        rows = slice(1+slot*p, 1+(slot+1)*p)
        for coordinate in indices:
            j = np.zeros(q); j[1+slot*p+coordinate] = 1.
            add(f"alpha_{k+1}_{coordinate+1}", a[coordinate], truth_a[coordinate], j, "log")
            j = np.zeros(q); j[rows] = -mu[coordinate]/tau
            j[1+slot*p+coordinate] += 1./tau
            add(f"mu_{k+1}_{coordinate+1}", mu[coordinate], truth_mu[coordinate], j, "logit")
        j = np.zeros(q); j[rows] = 1.
        add(f"tau_{k+1}", tau, truth_tau, j, "log")
        j = np.zeros(q); j[rows] = np.sqrt(p)*(v-v@mu)/tau
        add(f"balanced_mean_contrast_{k+1}", np.sqrt(p)*(v@mu), np.sqrt(p)*(v@truth_mu), j, "identity")
    covariance = model.information.covariance_for_jacobian(np.array(jacobians))
    se = np.sqrt(np.diag(covariance))
    z = float(norm.ppf(.975))
    records = []
    for name, value, truth, error, transform in zip(labels, values, truths, se, transforms):
        lower, upper = value-z*error, value+z*error
        if transform == "log":
            with np.errstate(over="ignore"):
                transformed = np.exp(np.log(value)+np.array([-1, 1])*z*error/value)
        elif transform == "logit":
            transformed = expit(logit(value)+np.array([-1, 1])*z*error/(value*(1-value)))
        else:
            transformed = np.array([lower, upper])
        transformed_valid = bool(np.all(np.isfinite(transformed)))
        records.append({"parameter": name, "truth": truth, "estimate": value, "error": value-truth,
                        "squared_error": (value-truth)**2, "Louis_SE": float(error),
                        "raw_interval": [lower, upper], "raw_covered": bool(lower <= truth <= upper),
                        "transformed_interval": transformed if transformed_valid else None,
                        "transformed_interval_valid": transformed_valid,
                        "transformed_covered": bool(transformed[0] <= truth <= transformed[1]) if transformed_valid else None})
    ordered = model.alpha[permutation]
    return {"targets": records, "truth_alignment": permutation, "alignment_cost": cost,
            "all_coordinate_alpha_RMSE": float(np.sqrt(np.mean((ordered-true_alpha)**2))),
            "all_coordinate_mu_RMSE": float(np.sqrt(np.mean((ordered/ordered.sum(1)[:, None]-true_alpha/true_alpha.sum(1)[:, None])**2))),
            "aggregate_note": "Coordinate averages are descriptive; only independent datasets count as Monte Carlo replicates."}


def global_tests(X, full, null, fixed_alpha):
    results = {}
    if not full.success or not null.success:
        return {name: {"valid": False, "reason": "invalid_full_or_restricted_fit"} for name in ("LRT", "Wald", "Score")}
    p = len(fixed_alpha)
    # The hypothesis identifies one fixed shape vector. A joint assignment can
    # sacrifice this correspondence to match an inaccurately fitted nuisance
    # component, so nuisance shapes and weights do not enter the Wald match.
    cost = np.mean((np.log(full.alpha)-np.log(fixed_alpha))**2, axis=1)
    matching_tolerance = 64*np.spacing(max(1., float(np.max(np.abs(cost)))))
    ambiguous = bool(not np.all(np.isfinite(cost)) or abs(cost[0]-cost[1]) <= matching_tolerance)
    component = None if ambiguous else int(np.argmin(cost))
    permutation = None if ambiguous else np.array([component, 1-component])
    metadata = {"full_to_null_permutation": permutation, "fixed_shape_matching_cost": cost,
                "tested_full_component": component, "ambiguous": ambiguous,
                "matching_tolerance": matching_tolerance,
                "rule": "minimum mean squared log-shape distance to the fixed null vector",
                "label_note": "Only the specified null vector defines the tested component; no generating labels or nuisance-component correspondence are used."}
    def result(stat):
        return {"valid": True, "statistic": float(stat), "df": p,
                "pvalue": float(chi2.sf(stat, p)), "reject_0.05": bool(chi2.sf(stat, p) < .05)}
    tolerance = max(1e-7, 64*np.spacing(max(1., abs(null.log_likelihood))))
    difference = full.log_likelihood-null.log_likelihood
    results["LRT"] = result(2*max(0., difference)) if difference >= -tolerance else {"valid": False, "reason": "full_likelihood_below_restricted"}
    try:
        if ambiguous:
            raise ValueError("ambiguous_tested_component_correspondence")
        results["Wald"] = result(full.information.component_wald(component, full.alpha[component]-fixed_alpha))
    except ValueError as exc:
        results["Wald"] = {"valid": False, "reason": str(exc)}
    try:
        null_full_info = StructuredInformation(X, null.pi, null.alpha)
        stat = null_full_info.quadratic_score()-null.information.quadratic_score()
        if not np.isfinite(stat) or stat < 0:
            raise ValueError("Invalid nuisance-adjusted score statistic")
        results["Score"] = result(stat)
        results["Score"]["secondary"] = True
    except ValueError as exc:
        results["Score"] = {"valid": False, "secondary": True, "reason": str(exc)}
    results["matching"] = metadata
    return results


def _fit_record(model):
    return {"pi": model.pi, "alpha": model.alpha, "log_likelihood": model.log_likelihood,
            "success": model.success, "reason": model.reason, "gradient_norm": model.gradient_norm,
            "starts": model.starts}


def run_task(index, output_root, *, max_seconds=6900, validation_p=None,
             design="original-constant-information"):
    specification = task_specification(index, design)
    p, delta = specification["p"], specification["delta"]
    n = 500
    if validation_p is not None:
        if validation_p not in (3, 5, 20):
            raise ValueError("Local validation permits only p=3,5,20")
        p, n = validation_p, 240
    elif not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("High-dimensional execution requires a Slurm compute allocation")
    if not 1 <= max_seconds <= 6900:
        raise ValueError("Application deadline must be between1 and6900 seconds")
    output = Path(output_root)/f"task-{index:03d}"
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    seeds = np.random.SeedSequence([20261125, specification["seed_namespace"], index, int(validation_p or 0)]).generate_state(4)
    code_paths = [Path(__file__), Path(__file__).with_name("highdim_fitting.py"), Path(__file__).with_name("highdim_information.py")]
    record = {"task_index": index, "pilot_only": True, "validation_only": validation_p is not None,
              "N": n, "p": p, "K": 2, "delta": delta, "data_seed": int(seeds[0]),
              "separation_design": design, "shape_pair": specification["shape_pair"],
              "seed_namespace": specification["seed_namespace"],
              "fit_seeds": [int(s) for s in seeds[1:]], "status": "running",
              "started_UTC": datetime.now(timezone.utc).isoformat(),
              "environment": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                              "platform": platform.platform(), "SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID"),
                              "SLURM_ARRAY_TASK_ID": os.environ.get("SLURM_ARRAY_TASK_ID"),
                              "threads": {key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}},
              "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in code_paths},
              "settings": {"starts_full": 4, "starts_restricted": 4, "null_warm_start": True,
                           "restricted_start_rule": "both assignments of the saved unrestricted fit, then both assignments of one data-derived start",
                           "em_max_iter": 100, "polish_max_iter": 1000, "gradient_tolerance": 1e-5,
                           "minimum_structured_information_rcond": 1e-12,
                           "application_deadline_seconds": max_seconds},
              "method": "Exact meanprecision EM with cached sufficient statistics and safeguarded coordinate Newton; exact-likelihood L-BFGS and structured Newton polishing. No Stirling or moment approximation of the fitted density.",
              "matching_rule": "Estimation uses global Hungarian alignment; Wald matches only the fixed null shape vector and flags numerical ties."}
    _atomic(output/"design.json", record, exclusive=True)
    def progress(stage):
        _atomic(output/"progress.json", {"stage": stage, "elapsed_seconds": time.perf_counter()-started,
                                       "UTC": datetime.now(timezone.utc).isoformat()})
    def callbacks(stage):
        return {"on_start": lambda index, seed: progress(f"{stage}:start-{index}:seed-{seed}"),
                "on_finish": lambda result: _atomic(output/f"{stage}-start-{result['start_index']:02d}.json", result, exclusive=True)}
    try:
        with deadline(max_seconds):
            pi, alpha, v = (generating_parameters(p, delta) if design == DESIGNS[0]
                            else well_separated_parameters(p, *specification["shape_pair"]))
            X, labels = generate(n, pi, alpha, int(seeds[0]))
            record["data_sha256"] = hashlib.sha256(X.astype("<f8").tobytes(order="C")).hexdigest()
            record["generating_pi"], record["generating_alpha"] = pi, alpha
            np.savez_compressed(output/"data.npz", X=X, labels=labels, pi=pi, alpha=alpha)
            progress("unrestricted_fit")
            full = fit(X, seed=int(seeds[1]), **callbacks("unrestricted"))
            _atomic(output/"full_initial.json", _fit_record(full), exclusive=True)
            progress("restricted_fit")
            null = fit(X, seed=int(seeds[2]), fixed_alpha=alpha[0],
                       initial=(full.pi, full.alpha), **callbacks("restricted"))
            _atomic(output/"restricted.json", _fit_record(null), exclusive=True)
            progress("unrestricted_null_warm_start")
            warm = fit(X, seed=int(seeds[3]), initial=(null.pi, null.alpha), n_starts=1, **callbacks("null-warm"))
            _atomic(output/"full_null_warm.json", _fit_record(warm), exclusive=True)
            full_starts = full.starts+warm.starts
            if warm.log_likelihood > full.log_likelihood:
                full = warm
            full.starts = full_starts
            progress("inference")
            record["full"], record["restricted"] = _fit_record(full), _fit_record(null)
            record["estimation"] = estimation_targets(full, pi, alpha, v) if full.success else {"valid": False, "reason": full.reason}
            record["tests"] = global_tests(X, full, null, alpha[0])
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
    parser.add_argument("--task-index", type=int, required=True, choices=range(4))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=6900.)
    parser.add_argument("--validation-p", type=int, choices=(3, 5, 20))
    parser.add_argument("--design", choices=DESIGNS, default=DESIGNS[0])
    args = parser.parse_args()
    result = run_task(args.task_index, args.output_dir, max_seconds=args.max_seconds,
                      validation_p=args.validation_p, design=args.design)
    print(json.dumps({key: result[key] for key in ("task_index", "status", "elapsed_seconds", "peak_RSS_MiB")}))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
