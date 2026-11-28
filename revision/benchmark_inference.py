"""Fixed-K and label-invariant wrong-K inference for the new benchmark."""

from types import SimpleNamespace

import numpy as np

from .campaign_worker import estimate_record
from .archive_impact import alignment, parameter_vectors
from .inference import covariance_from_information
from .likelihood import evaluate
from .opg import opg_covariance, opg_information


def mixture_moments_and_jacobian(pi, alpha):
    pi, alpha = np.asarray(pi), np.asarray(alpha)
    K, p = alpha.shape
    tau = alpha.sum(axis=1)
    mu = alpha/tau[:, None]
    denom = tau*(tau+1)
    component_second = alpha*(alpha+1)/denom[:, None]
    mean = pi @ mu
    variance = pi @ component_second - mean**2
    q = K-1+K*p
    Jmean, Jsecond = np.zeros((p, q)), np.zeros((p, q))
    Jpi = -pi[:, None]*pi[None, :-1]
    Jpi[:K-1] += np.diag(pi[:-1])
    Jmean[:, :K-1] = mu.T @ Jpi
    Jsecond[:, :K-1] = component_second.T @ Jpi
    for k in range(K):
        sl = slice(K-1+k*p, K-1+(k+1)*p)
        Jmean[:, sl] = pi[k]*(np.eye(p)-mu[k, :, None])/tau[k]
        Jsecond[:, sl] = pi[k]*(np.diag((2*alpha[k]+1)/denom[k])
            - component_second[k, :, None]*(2*tau[k]+1)/denom[k])
    Jvar = Jsecond-2*mean[:, None]*Jmean
    return np.r_[mean, variance], np.vstack([Jmean, Jvar])


def parameter_inference(X, row, true_pi, true_alpha):
    if not row.get("point_valid") or row.get("pi") is None:
        return {"valid_point_estimate": False, "error": "fit invalid or unavailable"}
    pi, alpha = np.asarray(row["pi"]), np.asarray(row["alpha"])
    ev = evaluate(X, pi, alpha)
    permutation = alignment(alpha, np.asarray(true_alpha))
    names, kinds, truth = parameter_vectors(np.asarray(true_pi), np.asarray(true_alpha))
    _, _, estimate = parameter_vectors(pi[permutation], alpha[permutation])
    common = {"names": names, "kinds": kinds, "truth": truth, "estimate": estimate,
              "alignment_permutation": permutation, "valid_point_estimate": True}
    result = {**common, "by_information": {}}
    for kind in ("Louis", "OPG"):
        try:
            if kind == "Louis":
                information = ev.information
                covariance = covariance_from_information(information)
            else:
                covariance = opg_covariance(X, pi, alpha)
                information = opg_information(X, pi, alpha)
            score_norm = float(np.sqrt(ev.score @ covariance @ ev.score))
            if not np.isfinite(score_norm) or score_norm > 1e-5:
                raise ValueError(f"information-whitened score {score_norm} exceeds 1e-5")
            fit = SimpleNamespace(pi=pi, alpha=alpha, information=information, success=True,
                                  start_records=[], log_likelihood=ev.log_likelihood,
                                  diagnostic_reason="ok")
            result["by_information"][kind] = estimate_record(fit, np.asarray(true_pi), np.asarray(true_alpha))
            result["by_information"][kind]["whitened_score_norm"] = score_norm
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            result["by_information"][kind] = {**common, "valid_inference": False,
                "valid_transformed_intervals": False, "se": None, "raw_lower": None,
                "raw_upper": None, "transformed_lower": None, "transformed_upper": None,
                "error": str(exc)}
    return result


def wrong_K_inference(X, row):
    if row.get("pi") is None:
        return {"point_valid": False, "error": "parameters unavailable"}
    pi, alpha = np.asarray(row["pi"]), np.asarray(row["alpha"])
    values, J = mixture_moments_and_jacobian(pi, alpha)
    p = alpha.shape[1]
    result = {"point_valid": row["point_valid"], "K": len(pi),
              "names": [f"mixture_mean_{j+1}" for j in range(p)] + [f"mixture_variance_{j+1}" for j in range(p)],
              "estimate": values, "se_valid": False,
              "interpretation": "Common mixture moments; no cross-K component truth matching or post-selection coverage"}
    order = np.lexsort(tuple((alpha/alpha.sum(axis=1)[:, None])[:, j] for j in range(p-1, -1, -1)))
    identity = SimpleNamespace(pi=pi, alpha=alpha, information=None, success=True,
                               start_records=[], log_likelihood=row["log_likelihood"], diagnostic_reason="ok")
    result["component_order"] = order
    result["ordered_pi"] = pi[order]
    result["ordered_alpha"] = alpha[order]
    names, kinds, ordered_values = parameter_vectors(pi[order], alpha[order])
    result["ordered_component_summary"] = {"names": names, "kinds": kinds,
        "estimate": ordered_values, "se": None, "valid_inference": False}
    if not row["point_valid"]:
        return result
    try:
        ev = evaluate(X, pi, alpha)
        covariance = covariance_from_information(ev.information)
        whitened = float(np.sqrt(ev.score @ covariance @ ev.score))
        if not np.isfinite(whitened) or whitened > 1e-5:
            raise ValueError("information-whitened score exceeds regular-inference tolerance")
        variance = np.diag(J @ covariance @ J.T)
        if np.any(variance < 0) or not np.all(np.isfinite(variance)):
            raise ValueError("Invalid mixture-moment delta variance")
        result.update(se_valid=True, se=np.sqrt(variance), whitened_score_norm=whitened)
        identity.information = ev.information
        component = estimate_record(identity, pi[order], alpha[order])
        result["ordered_component_summary"] = {k: component[k] for k in ("names", "kinds", "estimate", "se", "valid_inference")}
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        result["se_error"] = str(exc)
    return result
