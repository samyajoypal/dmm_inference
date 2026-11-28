"""Bounded, oracle-only moderate-separation calibration for recovery v4.

No fitted model, competitor ranking or selection criterion enters calibration.
Known-parameter MAP classification is accuracy-optimal, not ARI-optimal.
The chosen parameters are frozen before fresh validation; validation cannot
change the choice or trigger an automatic additional search.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import gammaln
from scipy.stats import t
from sklearn.metrics import adjusted_rand_score

from sim_dmm.scenarios import make_scenarios
from .benchmark_design import sample_hash, sample_with_labels
from .records import create_run, write_json


GRID = (.15, .25, .35, .50, .75, 1.)
TARGET = .91
TARGET_BAND = (.90, .92)
N = 500
CALIBRATION_REPETITIONS = 20
VALIDATION_REPETITIONS = 100
MAX_REFINEMENTS = 6
SEED_NAMESPACE = 971104


def data_seed(scenario, stage, candidate, replicate):
    """Independent 128-bit deterministic seeds; completed studies used uint32."""
    if scenario not in (1, 2) or stage not in (0, 1):
        raise ValueError("Only S1/S2 calibration(0) or validation(1) are defined")
    if isinstance(candidate, bool) or not 0 <= candidate < 12:
        raise ValueError("Candidate must be in 0..11")
    limit = CALIBRATION_REPETITIONS if stage == 0 else VALIDATION_REPETITIONS
    if isinstance(replicate, bool) or not 0 <= replicate < limit:
        raise ValueError("Replicate outside the declared stage")
    words = np.random.SeedSequence([20261126, SEED_NAMESPACE, scenario,
                                   stage, candidate, replicate]).generate_state(4)
    return sum(int(value) << (32 * index) for index, value in enumerate(words))


def parameters(scenario, coefficient):
    if scenario not in (1, 2) or not np.isfinite(coefficient) or not .15 <= coefficient <= 1.:
        raise ValueError("Only S1/S2 and lambda in [.15,1] are approved")
    original = make_scenarios(N=N)[scenario - 1]
    pi, alpha = original.pi.copy(), original.alpha.copy()
    tau = alpha.sum(axis=1)
    mu = alpha / tau[:, None]
    centre = pi @ mu
    return pi, (centre + coefficient * (mu - centre)) * tau[:, None]


def oracle_log_joint(X, pi, alpha):
    X, pi, alpha = np.asarray(X), np.asarray(pi), np.asarray(alpha)
    if (X.ndim != 2 or alpha.ndim != 2 or X.shape[1] != alpha.shape[1]
            or pi.shape != (len(alpha),) or np.any(X <= 0) or np.any(alpha <= 0)
            or np.any(pi <= 0) or not all(np.isfinite(v).all() for v in (X, pi, alpha))
            or not np.allclose(X.sum(axis=1), 1.) or not np.isclose(pi.sum(), 1.)):
        raise ValueError("Require finite positive compositions and mixture parameters")
    normalizer = gammaln(alpha.sum(axis=1)) - gammaln(alpha).sum(axis=1)
    return np.log(X) @ (alpha - 1.).T + normalizer + np.log(pi)


def matched_accuracy(labels, predicted, K):
    table = np.zeros((K, K), dtype=np.int64)
    np.add.at(table, (labels, predicted), 1)
    rows, columns = linear_sum_assignment(-table)
    return float(table[rows, columns].sum() / len(labels))


def summarize(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("A finite replicated metric is required")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    mcse = sd / np.sqrt(len(values))
    half = float(t.ppf(.975, len(values)-1) * mcse)
    return {"n": len(values), "mean": mean, "empirical_SD": sd,
            "Monte_Carlo_SE": float(mcse),
            "mean_MC95_t_interval": [mean-half, mean+half]}


def evaluate_candidate(scenario, coefficient, stage, candidate):
    pi, alpha = parameters(scenario, coefficient)
    repetitions = CALIBRATION_REPETITIONS if stage == 0 else VALIDATION_REPETITIONS
    replicates = []
    for replicate in range(repetitions):
        seed = data_seed(scenario, stage, candidate, replicate)
        X, labels = sample_with_labels(N, pi, alpha, seed)
        predicted = oracle_log_joint(X, pi, alpha).argmax(axis=1)
        replicates.append({"replicate": replicate, "data_seed": seed,
                           "data_sha256": sample_hash(X),
                           "labels_sha256": hashlib.sha256(labels.astype('<i8').tobytes()).hexdigest(),
                           "ARI": float(adjusted_rand_score(labels, predicted)),
                           "matched_accuracy": matched_accuracy(labels, predicted, len(pi)),
                           "true_class_counts": np.bincount(labels, minlength=len(pi))})
    return {"scenario": scenario, "N": N, "p": alpha.shape[1], "K": len(pi),
            "lambda": coefficient, "stage": "calibration" if stage == 0 else "validation",
            "candidate": candidate, "pi": pi, "alpha": alpha,
            "ARI": summarize([r['ARI'] for r in replicates]),
            "matched_accuracy": summarize([r['matched_accuracy'] for r in replicates]),
            "replicates": replicates}


def refinement_midpoint(candidates):
    """Refine a narrow adjacent bracket, deterministically resolving ties."""
    ordered = sorted(candidates, key=lambda row: row['lambda'])
    brackets = [(right['lambda']-left['lambda'], left['lambda'], right['lambda'])
                for left, right in zip(ordered[:-1], ordered[1:])
                if left['ARI']['mean'] <= TARGET <= right['ARI']['mean']]
    if not brackets:
        return None
    _, left, right = min(brackets)
    return .5*(left+right)


def choose_candidate(candidates):
    # This rule sees calibration means only, never validation or competitor fits.
    return min(candidates, key=lambda row: (abs(row['ARI']['mean']-TARGET), row['lambda']))


def protocol():
    return {"authority": "User approval of recovery v4 local stage, 2026-11-26",
            "scenarios": [1, 2], "N": N, "grid": GRID, "target": TARGET,
            "target_band": TARGET_BAND, "calibration_replicates_per_candidate": CALIBRATION_REPETITIONS,
            "max_refinements_per_scenario": MAX_REFINEMENTS,
            "maximum_calibration_datasets": 480,
            "validation_replicates_per_scenario": VALIDATION_REPETITIONS,
            "selection": "closest calibration mean ARI to .91; ties use smaller lambda",
            "refinement": "midpoint of narrowest adjacent bracket straddling .91; at most six",
            "seed_namespace": [20261126, SEED_NAMESPACE],
            "seeds": "128-bit SeedSequence states with distinct scenario/stage/candidate/replicate inputs",
            "evaluation": "known-parameter MAP classification only; MAP need not maximize ARI",
            "independence": "freeze chosen parameters before fresh validation; no retuning after validation",
            "resource_limits": {"wall_seconds": 1200, "address_space_GiB": 2, "workers": 1},
            "no_fitted_models": True, "no_HPC": True}


def run():
    if any(os.environ.get(name) != '1' for name in
           ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')):
        raise ValueError("Set OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1")
    ceiling = 2 * 1024**3
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY and hard < ceiling:
        ceiling = hard
    resource.setrlimit(resource.RLIMIT_AS, (ceiling, ceiling))
    started = time.perf_counter()
    def expired(signum, frame):
        raise TimeoutError("Approved 20-minute calibration ceiling reached")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 1200)
    output = create_run('medium-separation-calibration')
    write_json(output/'protocol.json', protocol())
    print(output, flush=True)
    scenarios, all_candidates, frozen = [], [], []
    try:
        for scenario in (1, 2):
            candidates = []
            for coefficient in GRID:
                row = evaluate_candidate(scenario, coefficient, 0, len(candidates))
                candidates.append(row)
                write_json(output/f'calibration-s{scenario}-candidate-{row["candidate"]:02d}.json', row)
            for _ in range(MAX_REFINEMENTS):
                midpoint = refinement_midpoint(candidates)
                if midpoint is None:
                    break
                row = evaluate_candidate(scenario, midpoint, 0, len(candidates))
                candidates.append(row)
                write_json(output/f'calibration-s{scenario}-candidate-{row["candidate"]:02d}.json', row)
            chosen = choose_candidate(candidates)
            frozen.append({k: chosen[k] for k in ('scenario', 'N', 'p', 'K', 'lambda', 'candidate', 'pi', 'alpha')})
            all_candidates.extend(candidates)
        freeze = {"frozen_UTC": datetime.now(timezone.utc).isoformat(),
                  "selection_source": "calibration only", "validation_started": False,
                  "scenarios": frozen}
        write_json(output/'frozen_design.json', freeze)
        frozen_hash = hashlib.sha256((output/'frozen_design.json').read_bytes()).hexdigest()
        for choice in frozen:
            validation = evaluate_candidate(choice['scenario'], choice['lambda'], 1, choice['candidate'])
            validation['target_band_met'] = bool(TARGET_BAND[0] <= validation['ARI']['mean'] <= TARGET_BAND[1])
            write_json(output/f'validation-s{choice["scenario"]}.json', validation)
            scenarios.append({**choice, 'validation_ARI': validation['ARI'],
                              'validation_matched_accuracy': validation['matched_accuracy'],
                              'target_band_met': validation['target_band_met']})
        assert hashlib.sha256((output/'frozen_design.json').read_bytes()).hexdigest() == frozen_hash
        all_seeds = [r['data_seed'] for c in all_candidates for r in c['replicates']]
        all_seeds += [data_seed(c['scenario'], 1, c['candidate'], rep)
                      for c in frozen for rep in range(VALIDATION_REPETITIONS)]
        assert len(set(all_seeds)) == len(all_seeds)
        summary = {"status": "completed", "scenarios": scenarios,
                   "calibration_datasets": sum(len(row['replicates']) for row in all_candidates),
                   "validation_datasets": 2*VALIDATION_REPETITIONS,
                   "all_seeds_unique": True, "frozen_design_sha256": frozen_hash,
                   "elapsed_seconds": time.perf_counter()-started,
                   "peak_RSS_MiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
                   "interpretation": "Difficulty calibration only; no fitted-method, inference, BIC or ICL performance claim."}
        write_json(output/'summary.json', summary)
        lines = ['MEDIUM-SEPARATION ORACLE CALIBRATION', '',
                 'No model fitting. Settings chosen using calibration only, frozen before independent validation.', '']
        for row in scenarios:
            ari, acc = row['validation_ARI'], row['validation_matched_accuracy']
            lines.append(f"S{row['scenario']}: lambda={row['lambda']:.9f}; validation ARI={ari['mean']:.6f} "
                         f"(MCSE={ari['Monte_Carlo_SE']:.6f}; MC95={ari['mean_MC95_t_interval']}); "
                         f"matched accuracy={acc['mean']:.6f}; target band met={row['target_band_met']}.")
        lines.extend(['', f"Calibration datasets: {summary['calibration_datasets']}; validation datasets: {summary['validation_datasets']}.",
                      f"Elapsed: {summary['elapsed_seconds']:.2f}s; peak RSS: {summary['peak_RSS_MiB']:.1f} MiB.",
                      'MAP is optimal for classification accuracy, not necessarily ARI.',
                      'Fitted-method results can differ. No validation-based retuning was performed.'])
        with (output/'summary.txt').open('x') as handle:
            handle.write('\n'.join(lines)+'\n')
        print('\n'.join(lines), flush=True)
        return output
    except BaseException as exc:
        write_json(output/'failure.json', {'status': 'timed_out' if isinstance(exc, TimeoutError) else 'failed',
                                          'error': f'{type(exc).__name__}: {exc}',
                                          'elapsed_seconds': time.perf_counter()-started})
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
