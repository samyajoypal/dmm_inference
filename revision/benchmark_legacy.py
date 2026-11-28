"""Isolated adapters for the unmodified recovered historical comparators.

The old fmvmm package is imported only in a subprocess, never into the current
likelihood runner. Native iteration limits and seed limitations are reported.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout, redirect_stderr
import importlib
import io
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np

from .records import write_json


LEGACY_METHODS = ("hard_dmm", "gdmm", "ndmm", "vdmm")


def fit(method, X, K, seed, vendor):
    vendor = Path(vendor).resolve()
    if not vendor.is_dir():
        raise ValueError("Frozen legacy source directory is missing")
    # The only fmvmm imported by this child is the frozen, older comparator
    # package. Do not mingle it with current pipeline modules in this process.
    if any(n == "fmvmm" or n.startswith("fmvmm.") for n in sys.modules):
        raise ValueError("Legacy adapter requires a fresh subprocess")
    sys.path.insert(0, str(vendor))
    np.random.seed(seed)
    if method == "gdmm":
        from other_dmm_methods.dmm_gem.core.dirmix import estimate
        pi, alpha = estimate(X, n_components=K, n_iter=50, step_size=.001)
        extra = {"native_converged": None, "native_iterations": 50,
                 "settings": {"n_iter": 50, "step_size": .001},
                 "limitation": "Fixed iterations without convergence flag; historical driver used step_size .001"}
    elif method == "ndmm":
        from other_dmm_methods.dmm_newton.contextmn.dirichlet.mixturemodel import DMM
        model = DMM(nmix=K)
        success = model.training(X.copy(), preproc=False, maxiter=1000)
        pi, alpha = model.beta, model.alpha
        extra = {"native_converged": bool(success), "settings": {"maxiter": 1000, "preproc": False},
                 "limitation": "Native stopping checks K-1 components; identical initial alpha rows"}
    elif method == "vdmm":
        import pandas as pd
        from fmvmm.utils.utils_dmm import kmeans_init
        from other_dmm_methods.vbdmm.DMM import DirichletMixtureModel
        pi0, alpha0 = kmeans_init(pd.DataFrame(X), K)
        model = DirichletMixtureModel(K=X.shape[1], I=K, U=np.asarray(alpha0).T,
                                     PI=np.asarray(pi0))
        model.extended_vi(X, max_steps=500)
        pi, alpha = model.get_params
        extra = {"native_converged": None, "native_iterations": 500,
                 "settings": {"max_steps": 500, "constructor_seed": 0,
                              "initialisation": "historical raw-simplex kmeans"},
                 "limitation": "Native constructor resets RNG to zero; fixed iterations, no convergence flag; variational objective"}
    elif method == "hard_dmm":
        import pandas as pd
        from fmvmm.mixtures.DMM_Class import DMM
        model = DMM(K, pd.DataFrame(X), method="meanprecision", initialization="KMeans",
                    tol=0, max_iter=25, print_log_likelihood=False, verbose=False)
        model.fit()
        pi, alpha = model.get_params()
        trace = np.asarray(model.log_likelihoods)
        native_converged = bool(len(trace) > 1 and trace[-1] == trace[-2])
        extra = {"native_converged": native_converged, "native_iterations": max(0, len(trace)-1),
                 "settings": {"max_iter": 25, "tol": 0, "method": "meanprecision"},
                 "limitation": "Classification updates, not soft observed-likelihood maximisation; historical defaults preserved"}
    else:
        raise ValueError("Unknown legacy comparator")
    pi, alpha = np.asarray(pi, float).ravel(), np.asarray(alpha, float)
    if (pi.shape != (K,) or alpha.shape != (K, X.shape[1]) or np.any(pi <= 0)
            or np.any(alpha <= 0) or not np.all(np.isfinite(pi)) or not np.all(np.isfinite(alpha))
            or not np.isclose(pi.sum(), 1, atol=1e-10, rtol=0)):
        raise ValueError("Native comparator returned invalid parameters")
    return {"status": "returned", "method": method, "K": K, "pi": pi,
            "alpha": alpha, "seed": seed, "parameter_modification": "none", **extra}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=LEGACY_METHODS, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--K", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    captured = io.StringIO()
    caught = []
    try:
        X = np.load(args.input, allow_pickle=False)
        with warnings.catch_warnings(record=True) as caught, redirect_stdout(captured), redirect_stderr(captured):
            warnings.simplefilter("always")
            result = fit(args.method, X, args.K, args.seed, args.vendor)
    except Exception as exc:
        result = {"status": "failed", "method": args.method, "K": args.K,
                  "error": f"{type(exc).__name__}: {exc}"}
    result.update(elapsed_seconds=time.perf_counter()-started,
                  warnings=sorted(set(f"{w.category.__name__}: {w.message}" for w in caught)),
                  captured_output=captured.getvalue()[-4000:])
    write_json(args.output, result)


if __name__ == "__main__":
    main()
