"""Bounded K=2 application comparator pilots using unchanged native methods.

Labels are never accepted as fitting inputs. All starts execute in isolated
process groups, with exclusive native output and full failure records. Returned
native Dirichlet parameters are evaluated without polishing or normalization.
These pilots assess feasibility; they do not establish inference calibration.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import warnings

import numpy as np
from scipy.special import xlogy
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from .realdata_information import terms_from_logx


METHODS = ("compositional", "gmm_alr_diag", "gmm_ilr_diag", "kmeans_alr",
           "kmeans_ilr", "gdmm", "ndmm", "vdmm", "hard_dmm")
LEGACY = ("gdmm", "ndmm", "vdmm", "hard_dmm")
MAX_SECONDS = 3540
MAX_START_SECONDS = 1700
MAX_WORKING_BYTES = 10 * 1024**3
NATIVE_PROTOCOL = {
    "gdmm": {"iterations":50,"step_size":.001,"initialisation":"native raw-simplex Kmeans,n_init50; NumPy outer seed supplied"},
    "ndmm": {"maxiter":1000,"preproc":False,"initialisation":"native identical alpha rows,random mixture weights; NumPy outer seed supplied"},
    "vdmm": {"max_steps":500,"initialisation":"native helper Kmeans random_state1, then native constructor resets NumPy seed0; outer starts can be identical"},
    "hard_dmm": {"max_iter":25,"tol":0,"method":"meanprecision","initialisation":"native helper Kmeans random_state1; outer starts can be identical"},
    "compositional": {"tolerance":1e-8,"initialisation":"native raw-simplex Kmeans,nstart20; supplied R seed"}}


def _clean(value):
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _write(path, value):
    with Path(path).open("x", encoding="utf8") as stream:
        json.dump(_clean(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def resource_estimate(n, p, method):
    if (type(n) is not int or type(p) is not int or not 3 <= n <= 1000
            or not 2 <= p <= 20000 or method not in METHODS):
        raise ValueError("Outside approved comparator dimensions/methods")
    # GDMM's original code creates a dense diagonal Q. It is deliberately not
    # replaced: allow old/new Q and caller arrays, then enforce the memory cap.
    native_dense = 2*p*p if method == "gdmm" else 0
    return {"estimated_working_bytes": int(8*(native_dense+12*n*p+80*p+8*n*n)),
            "native_dense_Q_bytes": int(8*p*p) if method == "gdmm" else 0,
            "note": "Conservative adapter/native-array estimate; library overhead excluded; GDMM native dense Q unchanged."}


def _validate(X, method):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("Expected a composition matrix")
    estimate = resource_estimate(*X.shape, method)
    if estimate["estimated_working_bytes"] > MAX_WORKING_BYTES:
        raise MemoryError("Comparator working-set estimate exceeds 10GiB")
    if (X.shape[0] > 300 or X.shape[1] > 20) and not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("High-dimensional comparator execution requires a Slurm compute job")
    if (not np.all(np.isfinite(X)) or np.any(X <= 0)
            or not np.allclose(X.sum(1),1.,rtol=0,atol=1e-10)):
        raise ValueError("Expected finite positive closed compositions; no replacement")
    return X, estimate


def coordinates(X, transform):
    """Last-part ALR or exact sequential Helmert ILR in O(Np) memory."""
    if transform not in ("alr", "ilr"):
        raise ValueError("Unsupported log-ratio transformation")
    X, _ = _validate(X, "kmeans_"+transform)
    logx = np.log(X)
    if transform == "alr":
        return logx[:, :-1]-logx[:, -1, None]
    j = np.arange(1, X.shape[1], dtype=float)
    prefix = np.cumsum(logx[:, :-1],axis=1)
    return (prefix-j[None,:]*logx[:,1:])/np.sqrt(j*(j+1))[None,:]


def transformed_fit(X, method, seed):
    """One seeded native sklearn start; diagonal GMM only, no PCA/scaling."""
    transform = "ilr" if "_ilr" in method else "alr"
    Y = coordinates(X, transform)
    if method.startswith("gmm_"):
        model = GaussianMixture(n_components=2, covariance_type="diag", n_init=1,
            max_iter=1000, tol=1e-6, reg_covar=1e-6, random_state=seed).fit(Y)
        posterior = model.predict_proba(Y)
        ll = float(model.score(Y)*len(Y))
        return {"status":"returned", "labels":posterior.argmax(1), "posterior":posterior,
                "weights":model.weights_, "means":model.means_, "covariances":model.covariances_,
                "log_likelihood":ll, "bic":float(model.bic(Y)),
                "icl":float(model.bic(Y)-2*xlogy(posterior,posterior).sum()),
                "native_converged":bool(model.converged_), "native_iterations":int(model.n_iter_),
                "covariance_type":"diag", "regularisation":1e-6,
                "criterion_scope":"Log-ratio coordinate density only; no cross-family raw BIC comparison.",
                "settings":{"max_iter":1000,"tol":1e-6,"n_init":1,"reg_covar":1e-6}}
    model = KMeans(n_clusters=2,n_init=1,max_iter=300,tol=1e-4,algorithm="lloyd",random_state=seed).fit(Y)
    return {"status":"returned", "labels":model.labels_, "centres":model.cluster_centers_,
            "inertia":float(model.inertia_), "native_iterations":int(model.n_iter_),
            "native_converged":None,
            "convergence_note":"sklearn exposes iteration count, not an independent convergence certificate",
            "settings":{"max_iter":300,"tol":1e-4,"n_init":1,"algorithm":"lloyd"}}


def evaluate_native_dirichlet(X, native):
    """Common exact density/score only; no covariance or parameter changes."""
    pi, alpha = np.asarray(native["pi"],dtype=float), np.asarray(native["alpha"],dtype=float)
    if (pi.shape != (2,) or alpha.shape != (2,X.shape[1]) or np.any(pi<=0)
            or np.any(alpha<=0) or not np.all(np.isfinite(pi)) or not np.all(np.isfinite(alpha))
            or not np.isclose(pi.sum(),1.,atol=1e-12,rtol=0)):
        raise ValueError("Native parameters invalid; no repair or normalization performed")
    ll,gamma,_,score = terms_from_logx(np.log(X),pi,alpha)
    transformed = np.r_[score[:1],score[1:]*alpha.ravel()]/len(X)
    maximum = float(np.max(np.abs(transformed)))
    q = 2*X.shape[1]+1
    entropy = float(-xlogy(gamma,gamma).sum())
    bic = float(-2*ll+q*np.log(len(X)))
    reported=native.get("native_log_likelihood",native.get("log_likelihood"))
    native_ll=None if reported is None else float(reported)
    if native_ll is not None and not np.isfinite(native_ll):
        native_ll=None
    native_posterior=native.get("native_responsibilities",native.get("responsibilities"))
    posterior_difference=None
    posterior_note="Native responsibilities were not supplied"
    if native_posterior is not None:
        native_posterior=np.asarray(native_posterior,dtype=float)
        if native_posterior.shape==gamma.shape and np.all(np.isfinite(native_posterior)):
            posterior_difference=float(np.max(np.abs(native_posterior-gamma)))
            posterior_note="Native posterior compared with common evaluation at exactly returned parameters"
        else:
            posterior_note="Native posterior shape or finite-value check failed; preserved in native output"
    return {"pi":pi,"alpha":alpha,"labels":gamma.argmax(1),"posterior":gamma,
            "log_likelihood":ll,"bic":bic,"icl":bic+2*entropy,"entropy":entropy,
            "native_reported_log_likelihood":native_ll,
            "native_log_likelihood_discrepancy":None if native_ll is None else native_ll-ll,
            "native_likelihood_discrepancy_direction":"native minus common exact returned-parameter evaluation",
            "native_posterior_max_discrepancy":posterior_difference,
            "native_posterior_comparison_note":posterior_note,
            "external_score_max_per_observation":maximum,
            "external_stationarity_pass":bool(maximum<=1e-6),
            "external_score_threshold":1e-6,
            "external_covariance_evaluated":False,"inference_validated":False,
            "parameter_modification":"none; common density/posterior/score evaluated at native returned parameters",
            "criterion_scope":"Descriptive finite-parameter DMM criteria; no regularity/curvature certification in comparison pilot"}


def _process(command, stdout, stderr, timeout, env):
    """Always kill/reap the whole native child group on deadline/interruption."""
    child = None
    with Path(stdout).open("xb") as out,Path(stderr).open("xb") as err:
        try:
            # A deadline raised inside Popen after the OS child exists but before
            # assignment would otherwise leave us without its handle. Defer the
            # parent's alarm until the handle is assigned, and restore the mask
            # within this enclosing cleanup scope so a pending alarm is safe.
            previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGALRM})
            try:
                child = subprocess.Popen(command,stdout=out,stderr=err,env=env,start_new_session=True)
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK,previous_mask)
            return child.wait(timeout=timeout)
        finally:
            # Also defer an outer alarm that coincides with a child's own timeout
            # until termination and reaping finish. The native process group is
            # bounded by its parent; no native algorithm or parameter is changed.
            cleanup_mask = signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGALRM})
            try:
                if child is not None:
                    if child.poll() is None:
                        try:
                            os.killpg(child.pid,signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    child.wait()
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK,cleanup_mask)


def run_comparison(X, spec, output_dir, *, on_progress=None, deadline_seconds=MAX_SECONDS):
    method = spec.get("method")
    if method not in METHODS or spec.get("K",2)!=2 or spec.get("n_starts",2)!=2:
        raise ValueError("Comparator pilot requires a declared method,K2 and exactly2 outer starts")
    if not np.isfinite(deadline_seconds) or not 0<deadline_seconds<=MAX_SECONDS:
        raise ValueError("Comparator deadline must be positive and <=3540 seconds")
    X,resources = _validate(X,method)
    directory = Path(output_dir)
    directory.mkdir(parents=True,exist_ok=True)
    scratch = directory/"comparison_native"
    scratch.mkdir(exist_ok=False)
    begun = time.monotonic()
    input_path = scratch/"X.npy"
    with input_path.open("xb") as stream:
        np.save(stream,X,allow_pickle=False)
    if method=="compositional":
        input_path = scratch/"X.csv"
        with input_path.open("x") as stream:
            np.savetxt(stream,X,delimiter=",",fmt="%.17g")
    seeds = [int(s) for s in np.random.SeedSequence([int(spec["seed"]),2,741]).generate_state(2)]
    starts=[]
    for index,seed in enumerate(seeds):
        remaining = deadline_seconds-(time.monotonic()-begun)
        if remaining<=0:
            starts.append({"start":index,"seed":seed,"status":"not_attempted",
                           "available":False,"deadline_hit":True,"reason":"task deadline exhausted"})
            break
        if on_progress:
            on_progress("comparison_start",start_index=index,method=method,seed=seed)
        native_path=scratch/f"start-{index:03d}.json"
        if method=="compositional":
            # Match isolated setup: user/site profiles may replace .libPaths and
            # select incompatible personal packages despite R_LIBS_USER.
            command=[str(spec.get("rscript","Rscript")),"--vanilla",str(Path(__file__).with_name("realdata_compositional_adapter.R")),
                     str(input_path),"2",str(seed%(2**31-1)),str(native_path),str(spec["r_library"])]
        elif method in LEGACY:
            command=[sys.executable,"-B","-m","revision.benchmark_legacy","--method",method,
                     "--input",str(input_path),"--output",str(native_path),"--vendor",str(spec["vendor"]),
                     "--K","2","--seed",str(seed)]
        else:
            command=[sys.executable,"-B","-m","revision.realdata_comparators","--child",method,
                     "--input",str(input_path),"--output",str(native_path),"--seed",str(seed)]
        started=time.monotonic()
        row={"start":index,"seed":seed,"method":method,"available":False,"command":command}
        native=None
        env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1",
             "MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1",
             "MPLCONFIGDIR":str(scratch/"matplotlib")}
        try:
            exitcode=_process(command,scratch/f"start-{index:03d}.stdout",scratch/f"start-{index:03d}.stderr",
                              min(MAX_START_SECONDS,remaining),env)
            row["process_exit_code"]=exitcode
            if not native_path.is_file():
                raise ValueError(f"Native process exited {exitcode} without output")
            native=json.loads(native_path.read_text())
            row["native"]=native
            if exitcode or native.get("status")!="returned":
                raise ValueError(f"Native status={native.get('status')}: {native.get('message',native.get('error','no returned estimate'))}")
            row.update(evaluate_native_dirichlet(X,native) if method in LEGACY or method=="compositional" else native)
            labels=np.asarray(row["labels"])
            if labels.shape!=(len(X),) or not np.all(np.isin(labels,[0,1])):
                raise ValueError("Invalid native cluster labels")
            if method.startswith("gmm_") and not np.isfinite(row["log_likelihood"]):
                raise ValueError("Nonfinite transformed GMM likelihood")
            if method.startswith("kmeans_") and not np.isfinite(row["inertia"]):
                raise ValueError("Nonfinite K-means inertia")
            row.update(status="returned",available=True,distinct_clusters=int(np.unique(labels).size))
        except subprocess.TimeoutExpired as exc:
            row.update(status="timeout",deadline_hit=True,reason=str(exc))
        except TimeoutError as exc:
            row.update(status="timeout",deadline_hit=True,reason=str(exc))
            raise
        except (ValueError,KeyError,TypeError,FileNotFoundError,RuntimeError,np.linalg.LinAlgError) as exc:
            row.update(status="failed",reason=f"{type(exc).__name__}: {exc}")
        finally:
            row["elapsed_seconds"]=time.monotonic()-started
            _write(directory/f"comparison-start-{index:03d}.json",row)
        starts.append(row)
        if on_progress:
            on_progress("comparison_start_finished",start_index=index,method=method,native_status=row["status"])
    candidates=[r for r in starts if r.get("available")]
    complete=len(starts)==2 and not any(r.get("deadline_hit") for r in starts)
    result={"status":"completed","method":method,"K":2,"pilot_only":True,
            "available":bool(candidates),"execution_complete":complete,"starts":starts,
            "native_protocol":NATIVE_PROTOCOL.get(method,"native sklearn settings retained in each start"),
            "elapsed_seconds":time.monotonic()-begun,"resource_estimate":resources,
            "labels_used_for_fitting":False,"inference_validated":False,
            "representation":("unchanged positive compositions" if method in LEGACY or method=="compositional"
                              else "sequential Helmert ILR, unchanged gene order; no scaling/PCA" if "_ilr" in method
                              else "ALR using last retained gene as reference; no scaling/PCA"),
            "selection_policy":"minimum inertia for Kmeans; otherwise maximum finite returned observed log likelihood, without modifying native estimates",
            "scope":"Feasibility pilot; native stopping/initialization differs by method; no superiority, bias or coverage claim"}
    if candidates:
        chosen=(min(candidates,key=lambda r:r["inertia"]) if method.startswith("kmeans_") else
                max(candidates,key=lambda r:r["log_likelihood"]))
        result["selected_start"]=chosen["start"]
        result["selected_native_converged"]=chosen.get("native_converged",chosen.get("native",{}).get("native_converged"))
        result["selected_result_validation"]=(
            "descriptive nonconverged GMM point only; native stopping criterion failed"
            if method.startswith("gmm_") and not result["selected_native_converged"] else
            "native GMM stopping criterion passed; no independent curvature or inference certificate"
            if method.startswith("gmm_") else
            "external DMM score passed; no curvature or inference certificate"
            if chosen.get("external_stationarity_pass") else
            "external DMM score did not pass; native returned point retained descriptively"
            if method in LEGACY or method=="compositional" else
            "native Kmeans finite-inertia point; no statistical inference supplied")
        for key in ("pi","alpha","labels","posterior","weights","means","covariances","centres",
                    "log_likelihood","bic","icl","inertia","distinct_clusters",
                    "external_stationarity_pass","external_score_max_per_observation","criterion_scope",
                    "native_reported_log_likelihood","native_log_likelihood_discrepancy",
                    "native_posterior_max_discrepancy"):
            if key in chosen:
                result[key]=chosen[key]
        result["selected_result_is_partial_diagnostic"]=not complete
    else:
        result["reason"]="No finite returned candidate; retained errors/timeouts are unavailable evidence, not comparative inferiority"
    return _clean(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child",choices=METHODS[1:5],required=True)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True)
    args=parser.parse_args()
    start=time.monotonic()
    try:
        X=np.load(args.input,allow_pickle=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result=transformed_fit(X,args.child,args.seed)
        result["warnings"]=sorted(set(str(w.message) for w in caught))
    except Exception as exc:
        result={"status":"failed","error":f"{type(exc).__name__}: {exc}"}
    result["elapsed_seconds"]=time.monotonic()-start
    _write(args.output,result)


if __name__=="__main__":
    main()
