"""Ordinary observed-information summaries and valid regular restrictions.

These are preparation utilities, not a claim of high-dimensional calibration.
No finite-sample precision correction is applied to real-data estimates. The
score test includes nuisance adjustment through the full inverse-information
operator. Equality of whole components (a singular mixture null) is excluded.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import gammaln, log_ndtr
from scipy.stats import norm

from .realdata_fitting import constraint_jacobian, constraint_values
from .realdata_information import RealDataInformation, DEFAULT_MAX_WORKING_BYTES


def _quadratic(value, covariance):
    factor = cho_factor(covariance, lower=True, check_finite=True)
    statistic = float(value @ cho_solve(factor, value))
    if not np.isfinite(statistic) or statistic < 0:
        raise ValueError("Invalid quadratic statistic")
    return statistic


def chi_square_test(statistic, df):
    """Numerical statistic with a stable integer-df chi-square reference tail.

    Real-data equality tests have df=K-1. For odd df the recurrence starts at
    Q(1/2,x)=2*Phi(-sqrt(2*x)); for even df it starts at Q(1,x)=exp(-x).
    Subsequent regularized-gamma recurrence terms are added in log space.
    Thus extreme finite statistics retain finite log-p values even when the
    ordinary probability underflows. No p-value is replaced by a display floor.
    ``valid`` is numerical validity, not established high-dimensional coverage.
    """
    if (isinstance(df, (bool, np.bool_)) or not isinstance(df, (int, np.integer))
            or df < 1 or not np.isscalar(statistic)):
        raise ValueError("Expected a positive integer df and scalar statistic")
    statistic = float(statistic)
    if not np.isfinite(statistic) or statistic < 0:
        raise ValueError("Chi-square statistic must be finite and nonnegative")
    if statistic == 0:
        logp = 0.
    else:
        x = statistic / 2.
        logx = np.log(x) if x > 0 else -np.inf
        if df % 2:
            logp = float(np.log(2.) + log_ndtr(-np.sqrt(statistic)))
            shape = .5
        else:
            logp = -x
            shape = 1.
        while shape < df / 2.:
            log_term = shape * logx - x - gammaln(shape + 1.)
            logp = float(np.logaddexp(logp, log_term))
            shape += 1.
    # A tiny positive log-tail can arise only from recurrence roundoff near p=1.
    if not np.isfinite(logp) or logp > 64*np.finfo(float).eps:
        raise ValueError("Invalid chi-square log survival probability")
    logp = min(0., logp)
    pvalue = float(np.exp(logp))
    return {"valid": True, "statistic": statistic, "df": int(df),
            "pvalue": pvalue, "log_pvalue": logp,
            "log10_pvalue": float(logp / np.log(10.)),
            "pvalue_underflow": pvalue == 0., "reason": "ok",
            "reference_distribution": "asymptotic_chi_square_fixed_K_regular_model",
            "finite_sample_calibration_established": False}


# Retain the internal name used by earlier revision helpers.
_test = chi_square_test


def _unavailable(reason, df):
    return {"valid": False, "statistic": None, "df": int(df), "pvalue": None,
            "log_pvalue": None, "log10_pvalue": None, "pvalue_underflow": False,
            "reference_distribution": "asymptotic_chi_square_fixed_K_regular_model",
            "finite_sample_calibration_established": False, "reason": str(reason)}


def tests_for_constraint(X, full, null, constraint, *, tangent_tolerance=1e-5,
                         max_working_bytes=DEFAULT_MAX_WORKING_BYTES):
    """LRT, raw-coordinate Wald and nuisance-adjusted score for K-1 equalities.

    Equal weights uses last-reference ALR contrasts; equal precision uses raw
    precision differences. Both have analytic, constant raw-coordinate J. LRT
    requires a valid tangent maximum at the null. Score additionally requires
    positive full information at that null and verifies tangent stationarity.
    """
    if constraint not in ("equal_weights", "equal_precision"):
        raise ValueError("Only regular equal-weight/equal-precision restrictions are supported")
    if not np.isfinite(tangent_tolerance) or tangent_tolerance <= 0:
        raise ValueError("Tangent score tolerance must be finite and positive")
    K, p = np.asarray(full.alpha).shape
    if K < 2 or np.asarray(null.alpha).shape != (K, p):
        raise ValueError("Incompatible full and restricted fits")
    df = K-1
    result = {name: _unavailable("fit_not_valid", df) for name in ("LRT", "Wald", "Score")}
    result.update(constraint=constraint, coordinates="eta_last_reference_then_raw_alpha",
                  null_tangent_score_norm=null.gradient_norm,
                  validity_scope="Numerical acceptance with a fixed-K regular-model chi-square reference; finite-sample/high-dimensional calibration is not established by this computation")
    if full.constraint is not None or null.constraint != constraint:
        raise ValueError("Fits do not match requested full/restricted models")
    J = constraint_jacobian(K, p, constraint)
    residual = constraint_values(null.pi, null.alpha, constraint)
    tolerance = 1e-10 if constraint == "equal_weights" else 1e-10 * max(1., float(null.alpha.sum(1).max()))
    result["null_constraint_residual"] = residual.tolist()
    feasible = bool(np.all(np.isfinite(residual)) and np.max(np.abs(residual)) <= tolerance)
    valid_null = (null.success and feasible and null.gradient_norm is not None
                  and np.isfinite(null.gradient_norm) and 0 <= null.gradient_norm <= tangent_tolerance)
    if not feasible:
        result["LRT"] = result["Score"] = _unavailable("null_not_feasible", df)
    if full.success:
        try:
            full_info = full.information or RealDataInformation(X, full.pi, full.alpha,
                max_working_bytes=max_working_bytes)
            values = constraint_values(full.pi, full.alpha, constraint)
            result["Wald"] = _test(_quadratic(values, full_info.covariance_for_jacobian(J)), df)
        except (ValueError, np.linalg.LinAlgError) as exc:
            result["Wald"] = _unavailable(exc, df)
    if full.success and valid_null:
        difference = full.log_likelihood-null.log_likelihood
        ll_tolerance = max(1e-8, 64*np.spacing(max(1., abs(null.log_likelihood))))
        if not np.isfinite(difference):
            result["LRT"] = _unavailable("nonfinite_likelihood_difference", df)
        elif difference < -ll_tolerance:
            result["LRT"] = _unavailable("full_likelihood_below_null", df)
        else:
            try:
                result["LRT"] = _test(2*max(0., difference), df)
            except ValueError as exc:
                result["LRT"] = _unavailable(exc, df)
    if valid_null:
        try:
            # Restricted info.solve projects onto the tangent; score testing
            # instead needs the full inverse to remove nuisance uncertainty.
            info = RealDataInformation(X, null.pi, null.alpha, max_working_bytes=max_working_bytes)
            inverse_score = info.solve(info.score)
            normal_cov = info.covariance_for_jacobian(J)
            adjusted = J @ inverse_score
            statistic = _quadratic(adjusted, normal_cov)
            tangent_squared = info.quadratic_score()-statistic
            roundoff = 1e-10 * max(1., info.quadratic_score(), statistic)
            if tangent_squared < -roundoff or tangent_squared > tangent_tolerance**2 + roundoff:
                raise ValueError("null_tangent_score_exceeds_tolerance")
            result["Score"] = _test(statistic, df)
            result["Score"]["nuisance_adjusted"] = True
        except (ValueError, np.linalg.LinAlgError) as exc:
            result["Score"] = _unavailable(exc, df)
    return result


def target_jacobian(pi, alpha, target, component, gene=None):
    """Analytic raw-coordinate row for pi_k, tau_k, or mu_kj."""
    K, p = alpha.shape
    if (isinstance(component, (bool, np.bool_)) or not isinstance(component, (int, np.integer))
            or not 0 <= component < K):
        raise ValueError("Invalid component index")
    row = np.zeros(K-1+K*p)
    k = int(component)
    if target == "weight":
        row[:K-1] = pi[k] * ((np.arange(K-1) == k).astype(float)-pi[:-1])
        return float(pi[k]), row
    block = slice(K-1+k*p, K-1+(k+1)*p)
    tau = float(alpha[k].sum())
    if target == "precision":
        row[block] = 1.
        return tau, row
    if target == "mean":
        if (isinstance(gene, (bool, np.bool_)) or not isinstance(gene, (int, np.integer))
                or not 0 <= gene < p):
            raise ValueError("Invalid gene index")
        mean = float(alpha[k, gene]/tau)
        row[block] = -mean/tau
        row[K-1+k*p+gene] += 1./tau
        return mean, row
    raise ValueError("Unknown scalar target")


def scalar_targets(info, *, gene_indices=(), confidence=.95):
    """Ordinary delta SEs and untruncated Wald intervals; selected means only.

    Each target is evaluated with a vector solve, never a q-by-q covariance.
    No precision debiasing or automatic gene selection is performed.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0,1)")
    z = float(norm.ppf((1+confidence)/2))
    rows = []
    for k in range(info.K):
        for target, gene in [("weight", None), ("precision", None)] + [("mean", j) for j in gene_indices]:
            estimate, jacobian = target_jacobian(info.pi, info.alpha, target, k, gene)
            variance = float(jacobian @ info.solve(jacobian))
            # K=1 has exactly fixed pi=1 and variance zero, not an estimate.
            deterministic = target == "weight" and info.K == 1
            valid = bool(np.isfinite(variance) and (variance > 0 or deterministic and variance == 0))
            se = float(np.sqrt(variance)) if valid else None
            rows.append({"target": target, "component": k, "gene_index": gene,
                         "estimate": estimate, "variance": variance, "se": se,
                         "lower": estimate-z*se if valid else None,
                         "upper": estimate+z*se if valid else None,
                         "confidence": confidence, "valid": valid,
                         "method": "ordinary_observed_information_delta",
                         "reason": "fixed_weight" if deterministic else "ok" if valid else "invalid_variance"})
    return rows
