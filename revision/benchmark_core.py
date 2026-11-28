"""Paired low-dimensional comparators; exact likelihood and explicit failures.

All benchmark fits are new results. Nothing here edits or substitutes a saved
original fit. Point-fit validity is distinct from regular covariance validity.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time
import warnings

import numpy as np
from scipy.linalg import helmert
from scipy.optimize import minimize
from scipy.special import xlogy
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from .fitting import _Parameterisation
from .inference import covariance_from_information
from .likelihood import evaluate, parameters_from_theta, theta_from_parameters


METHODS = ("dmm", "compositional", "gmm_ilr", "gmm_alr", "kmeans_ilr",
           "kmeans_alr", "ward_ilr", "spectral_ilr")
MIXTURES = METHODS[:4]
POINT_GRADIENT_TOLERANCE = 1e-6  # max |transformed score| / N
CURVATURE_TOLERANCE = 1e-7  # relative scaled negative eigenvalue tolerance
SE_SCORE_TOLERANCE = 1e-5  # full information-whitened score norm
HIGHER_FAILED_LL_TOLERANCE = 1e-7


def coordinates(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] not in (3, 5) or len(X) > 3000:
        raise ValueError("Approved benchmark uses p=3/5 and N<=3000 only")
    if np.any(X <= 0) or not np.all(np.isfinite(X)) or not np.allclose(X.sum(axis=1), 1, atol=1e-10, rtol=0):
        raise ValueError("Strictly positive compositions required; no replacement")
    H = helmert(X.shape[1], full=False)
    logx = np.log(X)
    return {"ilr": logx @ H.T, "alr": logx[:, :-1]-logx[:, -1, None]}


def start_seeds(seed, K):
    return [int(v) for v in np.random.SeedSequence([seed, K, 401]).generate_state(5)]


def shared_partitions(Y, K, seed):
    return [(s, KMeans(n_clusters=K, n_init=1, max_iter=300, random_state=s).fit_predict(Y))
            for s in start_seeds(seed, K)]


def moments_initial(X, labels, K, seed):
    rng = np.random.default_rng(seed)
    counts = np.bincount(labels, minlength=K)
    pi = (counts + .5) / (len(X)+.5*K)
    alpha = np.empty((K, X.shape[1]))
    for k in range(K):
        group = X[labels == k] if counts[k] >= 2 else X
        mean, variance = group.mean(axis=0), group.var(axis=0)
        candidate = mean*(1-mean)/np.maximum(variance, 1e-12)-1
        tau = np.median(candidate[candidate > 0]) if np.any(candidate > 0) else X.shape[1]
        alpha[k] = np.maximum(mean*np.clip(tau, .2, 500), .02)
    alpha *= np.exp(rng.normal(0, .15, alpha.shape))
    logpi = np.log(pi)+rng.normal(0, .1, K)
    pi = np.exp(logpi-logpi.max()); pi /= pi.sum()
    return pi, alpha


def point_diagnostics(X, pi, alpha):
    K, p = np.asarray(alpha).shape
    if not (1 <= K <= 6 and p in (3, 5) and len(X) <= 3000):
        raise ValueError("Outside controlled benchmark fit domain")
    mapping = _Parameterisation(K, p, "unrestricted", 0)
    z = mapping.encode(pi, alpha)
    _, _, J = mapping.decode(z)
    ev = evaluate(X, pi, alpha)
    gradient = float(np.max(np.abs(J.T @ ev.score))/len(X))
    scaled = J.T @ ev.information @ J / len(X)
    eig = np.linalg.eigvalsh((scaled+scaled.T)/2)
    curvature_ok = bool(eig[0] >= -CURVATURE_TOLERANCE*max(1., abs(eig[-1])))
    boundary = any(not lo+1e-6 < value < hi-1e-6 for value, (lo, hi) in zip(z, mapping.bounds))
    valid = bool(np.isfinite(ev.log_likelihood) and gradient <= POINT_GRADIENT_TOLERANCE
                 and curvature_ok and not boundary)
    whitened, covariance_valid, covariance_error = None, False, None
    try:
        covariance = covariance_from_information(ev.information)
        whitened = float(np.sqrt(ev.score @ covariance @ ev.score))
        covariance_valid = bool(valid and np.isfinite(whitened) and whitened <= SE_SCORE_TOLERANCE)
        if not covariance_valid:
            covariance_error = "point fit or information-whitened score fails regular-inference criterion"
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        covariance_error = str(exc)
    return ev, {"point_valid": valid, "scaled_score_max": gradient,
                "scaled_information_min_eigenvalue": float(eig[0]),
                "scaled_information_max_eigenvalue": float(eig[-1]),
                "negative_curvature": not curvature_ok, "boundary_hit": boundary,
                "whitened_score_norm": whitened, "covariance_valid": covariance_valid,
                "covariance_error": covariance_error}


def _polish(X, pi, alpha, max_steps=20):
    """Exact raw-coordinate Newton refinement, with positivity and no repairs."""
    K, p = alpha.shape
    theta = theta_from_parameters(pi, alpha)
    trajectory = []
    for _ in range(max_steps):
        ev, diagnostic = point_diagnostics(X, pi, alpha)
        norm = diagnostic["whitened_score_norm"]
        if diagnostic["boundary_hit"] or norm is None or norm <= SE_SCORE_TOLERANCE:
            break
        cov = covariance_from_information(ev.information)
        direction = cov @ ev.score
        slope = float(ev.score @ direction)
        if slope <= 0 or not np.all(np.isfinite(direction)):
            break
        accepted = False
        for j in range(35):
            trial = theta+(0.5**j)*direction
            try:
                p2, a2 = parameters_from_theta(trial, K, p)
                e2, d2 = point_diagnostics(X, p2, a2)
            except (ValueError, np.linalg.LinAlgError):
                continue
            change = e2.log_likelihood-ev.log_likelihood
            rounding = 8*np.finfo(float).eps*max(1., abs(ev.log_likelihood))
            if (not d2["boundary_hit"] and d2["whitened_score_norm"] is not None
                    and (change >= 1e-4*(.5**j)*slope or
                         (change >= -rounding and d2["whitened_score_norm"] < norm))):
                theta, pi, alpha = trial, p2, a2
                trajectory.append({"fraction": .5**j, "log_likelihood_change": float(change),
                                   "roundoff_allowance": rounding,
                                   "whitened_score_norm": d2["whitened_score_norm"]})
                accepted = True
                break
        if not accepted:
            break
    return pi, alpha, trajectory


def _mixture_result(X, pi, alpha, diagnostics, starts, method):
    ev = evaluate(X, pi, alpha, with_information=False)
    failed_better = any(not s.get("point_valid", False)
                        and s.get("log_likelihood") is not None
                        and s["log_likelihood"] > ev.log_likelihood+HIGHER_FAILED_LL_TOLERANCE
                        for s in starts)
    incomplete = len(starts) != 5 or any(s.get("method_deadline_hit") for s in starts)
    valid = bool(diagnostics["point_valid"] and not failed_better and not incomplete)
    q = len(pi)*X.shape[1]+len(pi)-1
    bic = float(-2*ev.log_likelihood+q*np.log(len(X)))
    entropy = float(-xlogy(ev.responsibilities, ev.responsibilities).sum())
    return {"method": method, "K": len(pi), "point_valid": valid,
            "higher_failed_start": failed_better, "incomplete_starts": incomplete, "pi": pi, "alpha": alpha,
            "log_likelihood": ev.log_likelihood, "bic": bic, "icl": bic+2*entropy,
            "entropy": entropy, "labels": ev.responsibilities.argmax(axis=1),
            "diagnostics": diagnostics, "starts": starts}


def fit_dmm(X, K, partitions):
    mapping = _Parameterisation(K, X.shape[1], "unrestricted", 0)
    starts = []
    for seed, labels in partitions:
        start_time = time.perf_counter()
        pi0, a0 = moments_initial(X, labels, K, seed)
        def objective(z):
            pi, alpha, J = mapping.decode(z)
            ev = evaluate(X, pi, alpha, with_information=False)
            return -ev.log_likelihood/len(X), -(J.T @ ev.score)/len(X)
        try:
            fitted = minimize(objective, mapping.encode(pi0, a0), jac=True, method="L-BFGS-B",
                              bounds=mapping.bounds, options={"maxiter": 1000, "ftol": 1e-15,
                              "gtol": 1e-11, "maxls": 50, "maxcor": 30})
            pi, alpha, _ = mapping.decode(fitted.x)
            pi, alpha, trajectory = _polish(X, pi, alpha)
            ev, diagnostic = point_diagnostics(X, pi, alpha)
            starts.append({"seed": seed, "pi": pi, "alpha": alpha,
                           "log_likelihood": ev.log_likelihood, **diagnostic,
                           "optimizer_success": bool(fitted.success), "message": str(fitted.message),
                           "iterations": int(fitted.nit), "polishing": trajectory})
        except TimeoutError as exc:
            starts.append({"seed": seed, "point_valid": False, "method_deadline_hit": True,
                           "error": str(exc), "seconds": time.perf_counter()-start_time})
            break
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            starts.append({"seed": seed, "point_valid": False, "error": str(exc)})
        starts[-1]["seconds"] = time.perf_counter()-start_time
    candidates = [s for s in starts if s.get("log_likelihood") is not None]
    if not candidates:
        return {"method": "dmm", "K": K, "point_valid": False, "starts": starts,
                "error": "all starts failed"}
    selected = max(candidates, key=lambda s: (s["point_valid"], s["log_likelihood"]))
    _, diagnostic = point_diagnostics(X, selected["pi"], selected["alpha"])
    return _mixture_result(X, selected["pi"], selected["alpha"], diagnostic, starts, "dmm")


def fit_compositional(X, K, seeds, scratch, adapter, library, timeout=60):
    scratch = Path(scratch)
    input_path = scratch / "X.csv"
    if not input_path.exists():
        np.savetxt(input_path, X, delimiter=",", fmt="%.17g")
    starts = []
    for index, seed in enumerate(seeds):
        output = scratch / f"R-K{K}-s{index}.json"
        cmd = ["Rscript", str(adapter), str(input_path), str(K), str(seed % (2**31-1)), str(output), str(library)]
        started = time.perf_counter()
        native = None
        try:
            process = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False,
                                     env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
            if not output.exists():
                raise ValueError(f"R exit {process.returncode}: {process.stderr[-1500:]}")
            native = json.loads(output.read_text())
            pi, alpha = np.asarray(native["pi"], float), np.asarray(native["alpha"], float)
            if pi.shape != (K,) or alpha.shape != (K, X.shape[1]):
                raise ValueError(f"requested K={K}, returned shapes {pi.shape}/{alpha.shape}")
            ev, diagnostic = point_diagnostics(X, pi, alpha)
            native_ll = native.get("log_likelihood")
            starts.append({"seed": seed, "pi": pi, "alpha": alpha, "log_likelihood": ev.log_likelihood,
                           "native": {k: v for k, v in native.items() if k not in ("pi", "alpha", "responsibilities")},
                           "native_output_path": str(output), "reported_likelihood_difference":
                           None if native_ll is None else ev.log_likelihood-float(native_ll), **diagnostic,
                           "stderr": process.stderr[-1500:]})
        except TimeoutError as exc:
            starts.append({"seed": seed, "point_valid": False, "native": native,
                           "method_deadline_hit": True, "error": str(exc),
                           "seconds": time.perf_counter()-started})
            break
        except (ValueError, KeyError, subprocess.TimeoutExpired, np.linalg.LinAlgError) as exc:
            starts.append({"seed": seed, "point_valid": False, "native": native,
                           "error": f"{type(exc).__name__}: {exc}"})
        starts[-1]["seconds"] = time.perf_counter()-started
    candidates = [s for s in starts if s.get("log_likelihood") is not None]
    if not candidates:
        return {"method": "compositional", "K": K, "point_valid": False,
                "starts": starts, "error": "all starts failed"}
    chosen = max(candidates, key=lambda s: (s["point_valid"], s["log_likelihood"]))
    _, diagnostic = point_diagnostics(X, chosen["pi"], chosen["alpha"])
    return _mixture_result(X, chosen["pi"], chosen["alpha"], diagnostic, starts, "compositional")


def fit_gmm(Y, K, partitions, method):
    starts, fitted = [], []
    d = Y.shape[1]
    for seed, labels in partitions:
        started = time.perf_counter()
        try:
            weights = np.bincount(labels, minlength=K)/len(Y)
            means = np.array([Y[labels == k].mean(axis=0) for k in range(K)])
            covs = np.array([(Y[labels == k]-means[k]).T @ (Y[labels == k]-means[k]) /
                             max(1, np.sum(labels == k)) + 1e-6*np.eye(d) for k in range(K)])
            model = GaussianMixture(n_components=K, covariance_type="full", n_init=1, max_iter=1000,
                                    tol=1e-6, reg_covar=1e-6, random_state=seed,
                                    weights_init=weights, means_init=means,
                                    precisions_init=np.linalg.inv(covs)).fit(Y)
            ll = float(model.score(Y)*len(Y))
            valid = bool(model.converged_ and np.isfinite(ll))
            starts.append({"seed": seed, "point_valid": valid, "log_likelihood": ll,
                           "iterations": int(model.n_iter_)})
            fitted.append((valid, ll, model))
        except (ValueError, np.linalg.LinAlgError) as exc:
            starts.append({"seed": seed, "point_valid": False, "error": str(exc)})
        starts[-1]["seconds"] = time.perf_counter()-started
    if not fitted:
        return {"method": method, "K": K, "point_valid": False, "starts": starts}
    valid, ll, model = max(fitted, key=lambda s: (s[0], s[1]))
    unresolved = any(not v and value > ll+HIGHER_FAILED_LL_TOLERANCE for v, value, _ in fitted)
    resp = model.predict_proba(Y)
    bic = float(model.bic(Y))
    return {"method": method, "K": K, "point_valid": bool(valid and not unresolved),
            "higher_failed_start": unresolved, "log_likelihood": ll, "bic": bic,
            "icl": float(bic-2*xlogy(resp, resp).sum()), "labels": resp.argmax(axis=1),
            "weights": model.weights_, "means": model.means_, "covariances": model.covariances_,
            "starts": starts, "regularisation": 1e-6,
            "criterion_note": "coordinate-space BIC/ICL; not cross-family simplex density comparison"}


def fit_cluster(Y, K, seed, method):
    if method.startswith("kmeans"):
        model = KMeans(n_clusters=K, n_init=20, max_iter=300, random_state=seed)
    elif method == "ward_ilr":
        model = AgglomerativeClustering(n_clusters=K, linkage="ward", metric="euclidean")
    elif method == "spectral_ilr":
        model = SpectralClustering(n_clusters=K, affinity="nearest_neighbors", n_neighbors=min(10, len(Y)-1),
                                   eigen_solver="arpack", random_state=seed, n_init=20,
                                   assign_labels="kmeans")
    else:
        raise ValueError("Unsupported clustering method")
    labels = model.fit_predict(Y)
    valid = np.unique(labels).size == K
    return {"method": method, "K": K, "point_valid": bool(valid), "labels": labels,
            "silhouette": float(silhouette_score(Y, labels)) if valid else None,
            "inertia": float(model.inertia_) if hasattr(model, "inertia_") else None}


def metrics(row, truth):
    if row.get("labels") is not None:
        row["ari"] = float(adjusted_rand_score(truth, row["labels"]))
        row["nmi"] = float(normalized_mutual_info_score(truth, row["labels"]))
    return row


def select_grid(rows, expected, criterion):
    available = [r for r in rows if r.get("point_valid") and r.get(criterion) is not None]
    complete = {r["K"] for r in available} == set(expected)
    chosen = (min(available, key=lambda r: (r[criterion], r["K"])) if criterion != "silhouette"
              else max(available, key=lambda r: (r[criterion], -r["K"]))) if available else None
    diagnostic = None if chosen is None else {k: chosen.get(k) for k in ("K", criterion, "ari", "nmi")}
    return {"criterion": criterion, "complete_grid": complete,
            "selected": diagnostic if complete else None,
            "partial_grid_diagnostic": diagnostic if not complete else None,
            "missing_K": sorted(set(expected)-{r["K"] for r in available})}
