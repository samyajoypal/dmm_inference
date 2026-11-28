"""HPC-only silhouette diagnostics of unchanged, saved real-data assignments.

The primary distance is Aitchison (Euclidean after CLR); raw-composition
Euclidean distance is a declared sensitivity. No fitting, label-based tuning,
start selection, or dimension reduction is performed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import signal
import sys
import time

import numpy as np
from sklearn.metrics import pairwise_distances, silhouette_samples


SOURCE_MANIFEST_SHA256 = "7f4f0f4b6471d8707fae33e0f5955ef6d0ebd1668534484967de4881995148c9"
METRICS = ("aitchison_clr_euclidean", "raw_composition_euclidean")
PRIMARY = METRICS[0]
MAX_SECONDS = 1100
TIE_TOLERANCE = 1e-10
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
EXPECTED_SHAPES = {"luad": (594, 15536), "coad": (521, 13111)}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_file(root, relative):
    root = Path(root).resolve()
    path = root / relative
    if Path(relative).is_absolute() or path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Artifact path must stay inside the source run")
    return path


def validate_compositions(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or min(X.shape) < 2 or not np.all(np.isfinite(X)) or np.any(X <= 0):
        raise ValueError("Compositions must be a finite, strictly positive N-by-p matrix")
    if not np.allclose(X.sum(1), 1., atol=1e-10, rtol=0):
        raise ValueError("Use the unchanged closed compositions; no normalization is performed")
    return X


def distance_matrices(X):
    """Calculate each full N-by-N distance matrix once, using every observation."""
    X = validate_compositions(X)
    clr = np.log(X)
    clr -= clr.mean(axis=1, keepdims=True)
    result = {}
    for metric, values in ((METRICS[0], clr), (METRICS[1], X)):
        distance = pairwise_distances(values, metric="euclidean", n_jobs=1)
        # The exact distance of a row to itself is zero; remove dot-product
        # roundoff on this known diagonal, without modifying off-diagonal values.
        np.fill_diagonal(distance, 0.)
        if (not np.all(np.isfinite(distance)) or np.any(distance < 0)
                or not np.allclose(distance, distance.T, atol=1e-10, rtol=1e-12)):
            raise ValueError("Distance matrix failed finite/nonnegative/symmetry checks")
        result[metric] = distance
    return result


def summarize_silhouette(distance, labels):
    """Mean and cluster diagnostics; one cluster and all-singleton cases undefined."""
    distance, labels = np.asarray(distance, float), np.asarray(labels)
    if (labels.ndim != 1 or distance.shape != (len(labels), len(labels))
            or not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0)):
        raise ValueError("Expected nonnegative integer assignments and matching distances")
    if (not np.all(np.isfinite(distance)) or np.any(distance < 0)
            or not np.allclose(np.diag(distance), 0., atol=1e-12, rtol=0)):
        raise ValueError("Invalid precomputed distances")
    names, counts = np.unique(labels, return_counts=True)
    base = {"n_observations": len(labels), "occupied_clusters": len(names),
            "cluster_sizes": {str(int(k)): int(n) for k, n in zip(names, counts)},
            "singleton_convention": "scikit-learn assigns zero silhouette to singleton observations"}
    if not 2 <= len(names) <= len(labels)-1:
        return {**base, "available": False, "mean": None,
                "reason": "Silhouette requires between 2 and N-1 occupied clusters"}
    values = silhouette_samples(distance, labels, metric="precomputed")
    if not np.all(np.isfinite(values)):
        raise ValueError("Nonfinite silhouette values")
    return {**base, "available": True, "reason": "ok", "mean": float(values.mean()),
            "negative_fraction": float(np.mean(values < 0)),
            "minimum": float(values.min()), "maximum": float(values.max()),
            "per_cluster": [{"cluster": int(k), "size": int(n),
                "mean": float(values[labels == k].mean()),
                "negative_fraction": float(np.mean(values[labels == k] < 0))}
                for k, n in zip(names, counts)]}


def select_silhouette_grid(rows, metric=PRIMARY):
    """Saved DMM fits only; no reranking starts or mixing comparator methods."""
    if metric not in METRICS:
        raise ValueError("Unknown prespecified distance")
    selected = {}
    for row in rows:
        if row.get("kind") != "selection" or row.get("K") not in range(2, 7):
            continue
        if row["K"] in selected:
            raise ValueError("Duplicate DMM K in saved grid")
        selected[row["K"]] = row
    invalid = [K for K in range(2, 7) if K not in selected
               or not selected[K].get("point_valid", False)
               or not selected[K].get("metrics", {}).get(metric, {}).get("available", False)]
    result = {"metric": metric, "expected_K": list(range(2, 7)), "unresolved_K": invalid,
              "complete_grid": not invalid, "selected_K": None, "tied_K": [],
              "tie_tolerance": TIE_TOLERANCE, "direction": "larger is better",
              "scope": "Maximal silhouette among unchanged likelihood-selected DMM fits at K=2..6; K=1 undefined"}
    if not invalid:
        best = max(row["metrics"][metric]["mean"] for row in selected.values())
        ties = sorted(K for K, row in selected.items()
                      if row["metrics"][metric]["mean"] >= best-TIE_TOLERANCE)
        result.update(selected_K=ties[0], tied_K=ties, maximum_mean=best,
                      K2_selected=ties[0] == 2, boundary_K6_selected=ties[0] == 6)
    return result


def verify_source(source_run):
    source_run = Path(source_run).resolve()
    path = source_run / "frozen_manifest.json"
    if sha256(path) != SOURCE_MANIFEST_SHA256:
        raise ValueError("Source run differs from the approved stage-two frozen manifest")
    manifest = json.loads(path.read_text())
    for relative, digest in manifest["files"].items():
        if sha256(relative_file(source_run, relative)) != digest:
            raise ValueError(f"Frozen source/input integrity failure: {relative}")
    config = json.loads((source_run / "configuration.json").read_text())
    if config.get("schema") != "realdata-selection-comparisons-v1" or config.get("validation_only") is not False:
        raise ValueError("Expected the approved production source run")
    return config, len(manifest["files"])


def load_assignments(source_run, spec):
    directory = Path(source_run) / "results" / f"task-{spec['task']:03d}"
    path = directory / "result.json"
    if not path.exists():
        raise ValueError(f"Missing saved task result: {path}")
    original_sha = sha256(path)
    record = json.loads(path.read_text())
    for key, expected in (("task", spec["task"]), ("dataset", spec["name"]),
                          ("K", spec["K"]), ("kind", spec["kind"]), ("method", spec["method"])):
        if record.get(key) != expected:
            raise ValueError(f"Saved result identity mismatch: {key}")
    row = {"task": spec["task"], "dataset": spec["name"], "K": spec["K"],
           "method": spec["method"], "kind": spec["kind"],
           "source_result": str(path), "source_result_sha256": original_sha,
           "source_status": record.get("status"), "point_valid": record.get("point_valid", False),
           "source_available": record.get("available", False),
           "metrics": {}}
    if not record.get("available", False):
        row.update(available=False, reason=record.get("reason") or
                   record.get("comparison", {}).get("reason") or "No saved assignments available")
        return row, None
    key = "gamma" if spec["kind"] == "selection" else "labels"
    artifact = record.get("artifacts", {}).get(key)
    if artifact is None:
        raise ValueError(f"Available result lacks saved {key} artifact")
    path = relative_file(directory, artifact["file"])
    if sha256(path) != artifact["sha256"]:
        raise ValueError("Saved assignment artifact hash mismatch")
    values = np.load(path, allow_pickle=False)
    if list(values.shape) != artifact["shape"]:
        raise ValueError("Saved assignment artifact shape mismatch")
    if key == "gamma":
        if (values.shape != (spec["N"], spec["K"]) or not np.all(np.isfinite(values))
                or np.any(values < 0) or not np.allclose(values.sum(1), 1., atol=1e-10, rtol=0)):
            raise ValueError("Invalid saved responsibilities")
        labels = values.argmax(1)
    else:
        labels = values
    if (labels.shape != (spec["N"],) or not np.issubdtype(labels.dtype, np.integer)
            or np.any(labels < 0) or np.any(labels >= spec["K"])):
        raise ValueError("Invalid saved cluster assignments")
    row.update(available=True, assignment_artifact=str(path), assignment_sha256=artifact["sha256"],
               assignment_rule="argmax saved gamma" if key == "gamma" else "unchanged saved labels")
    return row, labels


@contextmanager
def deadline(seconds):
    def expired(signum, frame):
        raise TimeoutError("Silhouette diagnostic reached its fixed 1100-second ceiling")
    old_handler = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def guard_hpc(dataset, max_seconds):
    if dataset not in EXPECTED_SHAPES or not 0 < max_seconds <= MAX_SECONDS:
        raise ValueError("Unapproved dataset or runtime budget")
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_CPUS_PER_TASK") != "1":
        raise ValueError("Real-data silhouette evaluation requires a one-CPU Slurm job")
    if any(os.environ.get(name) != "1" for name in THREAD_VARIABLES):
        raise ValueError("All numerical thread counts must be one before Python starts")
    memory = os.environ.get("SLURM_MEM_PER_NODE") or os.environ.get("SLURM_MEM_PER_CPU")
    if memory is None or not 0 < int(memory) <= 16384:
        raise ValueError("Slurm allocation must declare at most 16 GiB memory")


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def run(source_run, output_dir, dataset, max_seconds=MAX_SECONDS):
    guard_hpc(dataset, max_seconds)
    source_run, output_dir = Path(source_run).resolve(), Path(output_dir).resolve()
    if output_dir == source_run or output_dir.is_relative_to(source_run):
        raise ValueError("Write diagnostics to a separate new output directory")
    output_dir.mkdir(parents=True, exist_ok=False)
    start, cpu = time.perf_counter(), time.process_time()
    result = {"schema": "realdata-silhouette-v1", "dataset": dataset,
              "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
              "source_run": str(source_run), "source_frozen_manifest_sha256": SOURCE_MANIFEST_SHA256,
              "worker_sha256": sha256(__file__), "primary_metric": PRIMARY,
              "sensitivity_metric": METRICS[1], "subsampling": False,
              "tissue_labels_used": False, "refitting": False, "start_reselection": False,
              "scope": "Internal geometry of unchanged saved assignments; not inference coverage, biological truth, or a replacement for BIC/ICL",
              "slurm": {key: os.environ.get(key) for key in ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID",
                    "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_JOB_ACCOUNT", "SLURM_JOB_PARTITION")},
              "resources": {"cpu": 1, "memory_mib_ceiling": 16384, "internal_seconds": max_seconds,
                            "requested_Slurm_minutes": 20},
              "environment": {"python": sys.version, "executable": sys.executable,
                    "platform": platform.platform(), "hostname": platform.node(),
                    "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn")},
                    "thread_variables": {name: os.environ.get(name) for name in THREAD_VARIABLES}},
              "records": []}
    try:
        with deadline(max_seconds):
            config, count = verify_source(source_run)
            result["verified_frozen_files"] = count
            specs = [spec for spec in config["tasks"] if spec["name"] == dataset]
            if len(specs) != 15:
                raise ValueError("Expected six DMM fits plus nine comparator pilots")
            dataset_spec = next(d for d in config["datasets"] if d["name"] == dataset)
            if (dataset_spec["N"], dataset_spec["p"]) != EXPECTED_SHAPES[dataset]:
                raise ValueError("Unapproved real-data shape")
            input_path = relative_file(source_run, dataset_spec["input_directory"]) / "X.npy"
            result["input_X_sha256"] = sha256(input_path)
            X = np.load(input_path, mmap_mode="r", allow_pickle=False)
            if X.shape != EXPECTED_SHAPES[dataset]:
                raise ValueError("Actual input shape differs from the approved frozen matrix")
            started_distances = time.perf_counter()
            distances = distance_matrices(X)
            result["distance_seconds"] = time.perf_counter()-started_distances
            result["N"], result["p"] = X.shape
            for spec in specs:
                row, labels = load_assignments(source_run, spec)
                if labels is not None:
                    row["metrics"] = {metric: summarize_silhouette(distance, labels)
                                      for metric, distance in distances.items()}
                result["records"].append(row)
                write_json(output_dir / f"task-{spec['task']:03d}.json", row)
            result["selection"] = {metric: select_silhouette_grid(result["records"], metric)
                                   for metric in METRICS}
            result["status"] = "completed"
    except TimeoutError as exc:
        result.update(status="timeout", reason=str(exc))
    except Exception as exc:
        result.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    result.update(elapsed_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(output_dir / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=tuple(EXPECTED_SHAPES), required=True)
    parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    args = parser.parse_args()
    result = run(args.source_run, args.output_dir, args.dataset, args.max_seconds)
    print(json.dumps({key: result[key] for key in ("dataset", "status", "elapsed_seconds")}))
    raise SystemExit(0 if result["status"] == "completed" else 1)


if __name__ == "__main__":
    main()
