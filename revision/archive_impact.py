"""Re-evaluate archived estimates on verified reconstructed data, without fitting.

Saved raw CSVs do not contain samples, covariances, SEs, or convergence records.
The documented sampler and seed are therefore a reconstruction hypothesis:
information is evaluated only when its likelihood matches the archived value.
No result here replaces a submitted number or establishes historical convergence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm

from sim_dmm.scenarios import make_scenarios
from .inference import (covariance_from_information, mixing_weight_covariance,
                        positive_wald_interval, probability_wald_interval)
from .likelihood import evaluate, log_likelihood
from .records import REPOSITORY, create_run, write_json


LIKELIHOOD_TOLERANCE = 1e-7  # absolute; fixed before examining all records
SUMMARY_TOLERANCE = 1e-8
Z = float(norm.ppf(.975))


def historical_sample(n, pi, alpha, seed):
    """Exact local-RNG version of historical multinomial/fallback/shuffle draws.

    fmvmm's dirichlet.rvs had no random_state argument. The generic mixture
    sampler drew a seed for each nonempty component, temporarily seeded the
    legacy global RNG, then used np.random.dirichlet. RandomState reproduces
    those draws without touching process-global random state.
    """
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.asarray(pi) / np.sum(pi))
    blocks = []
    for k, count in enumerate(counts):
        if count:
            component_seed = int(rng.integers(0, 2**32 - 1))
            blocks.append(np.random.RandomState(component_seed).dirichlet(alpha[k], size=count))
    return np.vstack(blocks)[rng.permutation(n)]


def alignment(alpha, truth):
    rows, columns = linear_sum_assignment(np.linalg.norm(alpha[:, None] - truth[None, :], axis=2))
    return rows[np.argsort(columns)]


def parameter_vectors(pi, alpha):
    K, p = alpha.shape
    tau = alpha.sum(axis=1)
    mu = alpha / tau[:, None]
    names = [rf"$\pi_{{{k+1}}}$" for k in range(K)]
    names += [rf"$\alpha_{{{k+1}{j+1}}}$" for k in range(K) for j in range(p)]
    names += [rf"$\mu_{{{k+1},{j+1}}}$" for k in range(K) for j in range(p)]
    names += [rf"$\tau_{{{k+1}}}$" for k in range(K)]
    kinds = ["pi"] * K + ["alpha"] * (K*p) + ["mu"] * (K*p) + ["tau"] * K
    return names, kinds, np.r_[pi, alpha.ravel(), mu.ravel(), tau]


def archived_standard_errors(pi_raw, alpha_raw, covariance, permutation):
    """Isolate the weight fix while reproducing other historical SE calculations.

    The historical finite-difference mu/tau Jacobian is retained here to avoid
    attributing an additional numerical implementation change to the weight fix.
    Negative variances are rejected, never clipped into apparently valid SEs.
    """
    K, p = alpha_raw.shape
    pi = pi_raw[permutation]
    alpha = alpha_raw[permutation]
    alpha_indices = np.concatenate([np.arange(k*p, (k+1)*p) for k in permutation])
    cov_alpha = covariance[K-1:, K-1:][np.ix_(alpha_indices, alpha_indices)]
    old_weight_covariance = mixing_weight_covariance(pi, covariance)
    fixed_weight_covariance = mixing_weight_covariance(pi_raw, covariance, permutation)

    def derived(flat):
        matrix = flat.reshape(K, p)
        tau = matrix.sum(axis=1)
        return np.r_[(matrix / tau[:, None]).ravel(), tau]

    flat = alpha.ravel()
    y = derived(flat)
    jacobian = np.empty((len(y), len(flat)))
    for j in range(len(flat)):
        shifted = flat.copy()
        shifted[j] += 1e-6
        jacobian[:, j] = (derived(shifted) - y) / 1e-6
    variance_other = np.r_[np.diag(cov_alpha), np.diag(jacobian @ cov_alpha @ jacobian.T)]
    variances_old = np.r_[np.diag(old_weight_covariance), variance_other]
    variances_fixed = np.r_[np.diag(fixed_weight_covariance), variance_other]
    if np.any(variances_old <= 0) or np.any(variances_fixed <= 0):
        raise ValueError("Nonpositive variance in reconstructed inference")
    return np.sqrt(variances_old), np.sqrt(variances_fixed)


def interval_summaries(estimates, standard_errors, truth, kinds, *, transformed=False):
    lo = estimates - Z * standard_errors
    hi = estimates + Z * standard_errors
    if transformed:
        for j, kind in enumerate(kinds):
            function = probability_wald_interval if kind in ("pi", "mu") else positive_wald_interval
            lo[:, j], hi[:, j] = function(estimates[:, j], standard_errors[:, j])
    covered = (lo <= truth) & (truth <= hi)
    return {"mean_se": np.mean(standard_errors, axis=0),
            "mean_ci_len": np.mean(hi-lo, axis=0), "cover": np.mean(covered, axis=0)}, covered


def estimate_summaries(estimates, truth):
    return {"true": truth, "mean": estimates.mean(axis=0),
            "bias": estimates.mean(axis=0)-truth,
            "rmse": np.sqrt(np.mean((estimates-truth)**2, axis=0)),
            "emp_se": estimates.std(axis=0, ddof=1)}


def _comparison(calculated, saved, names):
    differences = {key: np.abs(values - np.asarray([float(saved[name][key]) for name in names]))
                   for key, values in calculated.items()}
    return {"absolute_tolerance": SUMMARY_TOLERANCE,
            "max_abs_difference_by_field": {key: float(value.max()) for key, value in differences.items()},
            "all_match": all(np.all(value <= SUMMARY_TOLERANCE) for value in differences.values())}


def audit_scenario(project_root, number, scenario, saved, output):
    source = project_root / f"sim_dmm/out/raw/raw_dataset{number}.csv"
    with source.open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < 2 or len({int(row["rep"]) for row in rows}) != len(rows):
        raise ValueError("Expected at least two uniquely identified archived replicates")
    names, kinds, truth = parameter_vectors(scenario.pi, scenario.alpha)
    if set(saved) != set(names):
        raise ValueError(f"Unexpected saved summary parameters in Scenario {number}")
    estimates, old_se, fixed_se, records = [], [], [], []
    for row in rows:
        pi_raw = np.asarray(json.loads(row["pi_hat"]), dtype=float)
        alpha_raw = np.asarray(json.loads(row["alpha_hat"]), dtype=float)
        if alpha_raw.shape != scenario.alpha.shape or pi_raw.shape != scenario.pi.shape:
            raise ValueError("Archived estimates have unexpected dimensions")
        permutation = alignment(alpha_raw, scenario.alpha)
        _, _, estimate = parameter_vectors(pi_raw[permutation], alpha_raw[permutation])
        estimates.append(estimate)
        seed = scenario.seed + 10000 + int(row["rep"])
        data = historical_sample(scenario.N, scenario.pi, scenario.alpha, seed)
        archived_ll = float(row["loglik"])
        reconstructed_ll = log_likelihood(data, pi_raw, alpha_raw)
        difference = reconstructed_ll - archived_ll
        record = {"rep": int(row["rep"]), "candidate_seed": seed,
                  "permutation": permutation, "archived_log_likelihood": archived_ll,
                  "reconstructed_log_likelihood": reconstructed_ll,
                  "log_likelihood_difference": difference,
                  "likelihood_matches": bool(abs(difference) <= LIKELIHOOD_TOLERANCE),
                  "reconstructed_data_sha256": hashlib.sha256(data.astype("<f8").tobytes()).hexdigest()}
        if record["likelihood_matches"]:
            try:
                evaluation = evaluate(data, pi_raw, alpha_raw)
                covariance = covariance_from_information(evaluation.information)
                before, after = archived_standard_errors(pi_raw, alpha_raw, covariance, permutation)
                record.update({"inference_reconstructed": True,
                               "standardised_score_norm": float(np.sqrt(evaluation.score @ covariance @ evaluation.score)),
                               "estimate_aligned": estimate,
                               "se_historical_formula": before, "se_corrected_formula": after})
                old_se.append(before)
                fixed_se.append(after)
            except (ValueError, np.linalg.LinAlgError) as exc:
                record.update({"inference_reconstructed": False, "failure": str(exc)})
        records.append(record)
    estimates = np.asarray(estimates)
    estimate_stats = estimate_summaries(estimates, truth)
    provenance = _comparison(estimate_stats, saved, names)
    report = {"scenario": number, "name": scenario.name, "N": scenario.N,
              "K": scenario.K, "p": scenario.p, "replicates": len(rows),
              "generating_parameters": {"pi": scenario.pi, "alpha": scenario.alpha,
                                        "scenario_seed": scenario.seed},
              "raw_columns": list(rows[0]), "estimate_summary_comparison": provenance,
              "reconstruction": {"seed_formula": "scenario.seed + 10000 + rep",
                                 "likelihood_absolute_tolerance": LIKELIHOOD_TOLERANCE,
                                 "likelihood_matches": sum(r["likelihood_matches"] for r in records),
                                 "max_abs_likelihood_difference": max(abs(r["log_likelihood_difference"]) for r in records),
                                 "inference_reconstructed": len(old_se)},
              "nonidentity_permutations": sum(not np.array_equal(r["permutation"], np.arange(scenario.K)) for r in records)}
    # Do not silently select a successful subset as though it were the full run.
    if len(old_se) == len(rows):
        old_se, fixed_se = np.asarray(old_se), np.asarray(fixed_se)
        old, old_cover = interval_summaries(estimates, old_se, truth, kinds)
        fixed, fixed_cover = interval_summaries(estimates, fixed_se, truth, kinds)
        transformed, transformed_cover = interval_summaries(estimates, fixed_se, truth, kinds, transformed=True)
        report["historical_formula_vs_saved_summary"] = _comparison({**estimate_stats, **old}, saved, names)
        report["max_standardised_score_norm_at_archived_estimates"] = max(r["standardised_score_norm"] for r in records)
        report["parameter_comparison"] = []
        for j, (name, kind) in enumerate(zip(names, kinds)):
            report["parameter_comparison"].append({"parameter": name, "kind": kind, "true": truth[j],
                "historical_raw_interval": {key: value[j] for key, value in old.items()},
                "corrected_raw_interval": {key: value[j] for key, value in fixed.items()},
                "corrected_marginal_transformed_interval": {key: value[j] for key, value in transformed.items()},
                "weight_fix_coverage_flips": int(np.count_nonzero(old_cover[:, j] != fixed_cover[:, j])),
                "transformation_coverage_flips": int(np.count_nonzero(fixed_cover[:, j] != transformed_cover[:, j])),
                "max_absolute_se_change": float(np.max(np.abs(fixed_se[:, j]-old_se[:, j]))),
                "max_relative_se_change": float(np.max(np.abs(fixed_se[:, j]/old_se[:, j]-1)))})
        report["interpretation"] = ("Full reconstructed run; compare summary agreement before relating effects to submission. "
            "Transformed intervals are marginal log/logit sensitivity calculations, not a reconstruction of "
            "the manuscript's multivariate ALR interval procedure.")
    else:
        report["interpretation"] = ("No complete verified data reconstruction. Missing samples/SEs/covariances "
            "prevent a defensible full-run numerical correction. No corrected coverage is reported.")
    write_json(output / f"scenario-{number}-replicates.json", records)
    return report


def build_report(project_root, output):
    summary_source = project_root / "sim_dmm/out/clean/paper_summary_all.csv"
    with summary_source.open() as handle:
        rows = list(csv.DictReader(handle))
    saved = {i: {r["Parameter"]: r for r in rows if int(r["Dataset"]) == i} for i in range(1, 5)}
    scenarios = [audit_scenario(project_root, i, scenario, saved[i], output)
                 for i, scenario in enumerate(make_scenarios(), 1)]
    inputs = [summary_source]
    inputs.extend(project_root / f"sim_dmm/out/raw/raw_dataset{i}.csv" for i in range(1, 5))
    inputs.extend(project_root / "sim_dmm" / name for name in ("run_sims.py", "simulate.py", "scenarios.py", "pi_delta.py", "metrics.py"))
    tests = []
    for path in sorted((project_root / "sim_dmm/out/tests").glob("*.csv")):
        with path.open() as handle:
            reader = csv.DictReader(handle)
            content = list(reader)
        inputs.append(path)
        aggregate = ("RejectionRate" in reader.fieldnames or
                     {"WaldPower", "LRTPower", "ScorePower"}.issubset(reader.fieldnames))
        if not aggregate or "rep" in reader.fieldnames:
            raise ValueError(f"Unexpected test archive schema; inspect before classifying {path}")
        tests.append({"file": str(path.relative_to(project_root)), "columns": reader.fieldnames,
                      "rows": len(content), "contains_replicate_fits_or_covariances": False})
    manifest_path = REPOSITORY / "revision/provenance/submission_manifest.json"
    historical = json.loads(manifest_path.read_text())["historical_source"]
    sampling_files = ("fmvmm/distributions/dirichlet.py", "fmvmm/utils/utils_mixture.py")
    return {"scope": "Archived parameter re-evaluation only; zero model fits; no submitted files changed.",
            "input_sha256": {str(p.relative_to(project_root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
            "historical_sampling_reference": {"git_commit": historical["git_commit"],
                "archived_source_files": {p: historical["files"][p] for p in sampling_files},
                "baseline_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()},
            "scenarios": scenarios, "test_archive_inventory": tests,
            "test_impact_limit": "Saved size/power CSVs contain aggregate rejection rates, not per-replicate "
            "null/full fits, scores, information or p-values. Corrected score/restricted-fit impact cannot "
            "be recovered from these summaries. A new calibration pilot is separate evidence, not a paired replacement.",
            "weight_permutation_scope": "For K=2 the ALR Jacobian has entries +/- pi1*pi2. Swapping labels "
            "leaves both marginal weight SEs unchanged for a fixed scalar eta covariance. The defect can "
            "affect K>=3; all four archived main scenarios have K>=3.",
            "limitations": ["Likelihood agreement is strong reconstruction evidence, not a stored sample hash from the original run.",
                            "Historical optimisation/convergence diagnostics were not saved and are not recreated by this audit.",
                            "Marginal log/logit intervals are a sensitivity calculation, not joint simplex confidence regions or an exact replay of an ALR interval construction.",
                            "Only a full matched run is summarised; failed reconstructions are retained explicitly."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=REPOSITORY.parent)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    output = create_run("archive-impact", args.run_id)
    try:
        report = build_report(args.project_root.resolve(), output)
        write_json(output / "impact.json", report)
        write_json(output / "status.json", {"status": "complete", "models_fitted": 0})
    except Exception as exc:
        write_json(output / "status.json", {"status": "failed", "error": str(exc)})
        raise
    print(output)


if __name__ == "__main__":
    main()
