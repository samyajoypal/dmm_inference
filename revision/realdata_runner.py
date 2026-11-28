"""Freeze the approved real-data pilot without fitting or evaluating a model.

Only the existing application CSVs are read.  Removing every gene containing
any zero and then closing each row reproduces the submitted preprocessing.
No source matrix, saved model or historical output is modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .records import REPOSITORY, create_run, write_json


SCHEMA = "realdata-pilot-v1"
MAX_SECONDS = 3540
MODEL_FILES = ("alpha_hat.csv", "mu_hat.csv", "pi_hat.csv", "s_hat.csv")
DATASETS = (
    {"name": "luad", "N": 594, "p": 15536, "K": 2,
     "raw_sha256": "524677f50b7962a087d4abe550dc2a780a6fc0a2ba9332393d726d8ac388b164",
     "class_counts": {"Cancer": 535, "No Cancer": 59}},
    {"name": "coad", "N": 521, "p": 13111, "K": 2,
     "raw_sha256": "c3cee8b9b038b70e65a2961077d267e61e0a56cf8197113b5b07005464e2423b",
     "class_counts": {"Cancer": 480, "No Cancer": 41}},
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(array):
    """Platform-independent receipt for the C-order binary64 numerical matrix."""
    return hashlib.sha256(np.asarray(array, dtype="<f8").tobytes(order="C")).hexdigest()


def relative_file(root, relative):
    root = Path(root).resolve()
    path = root / relative
    if Path(relative).is_absolute() or root not in path.resolve().parents or path.is_symlink():
        raise ValueError("Bundle paths must be ordinary files inside the run directory")
    return path


def preprocess_csv(path, *, chunksize=24):
    """Two bounded passes; no data-derived fitting, likelihood or information."""
    path = Path(path)
    before = sha256(path)
    with path.open(newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    if len(header) != len(set(header)) or header.count("Class") != 1:
        raise ValueError("Expected unique gene headers and one Class column")
    genes = [name for name in header if name != "Class"]
    keep = np.ones(len(genes), dtype=bool)
    labels, n, zero_count = [], 0, 0
    with pd.read_csv(path, chunksize=chunksize) as chunks:
        for chunk in chunks:
            values = chunk[genes].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError("Expression measurements must be finite and nonnegative")
            if chunk["Class"].isna().any():
                raise ValueError("Class labels must be present")
            keep &= np.all(values != 0, axis=0)
            zero_count += int(np.count_nonzero(values == 0))
            n += len(chunk)
            labels.extend(chunk["Class"].astype(str).tolist())
    retained = np.asarray(genes, dtype=str)[keep]
    if n < 2 or len(retained) < 2:
        raise ValueError("Need at least two observations and retained genes")
    # Explicit reindexing preserves the historical retained-column order.
    values = pd.read_csv(path, usecols=retained.tolist())[retained.tolist()].to_numpy(dtype=np.float64)
    X = values / values.sum(axis=1, keepdims=True)
    if not np.all(np.isfinite(X)) or np.any(X <= 0):
        raise ValueError("Closure did not produce strictly positive finite data")
    if sha256(path) != before:
        raise ValueError("Source CSV changed while preparing the bundle")
    names, counts = np.unique(labels, return_counts=True)
    record = {"source": str(path.resolve()), "raw_sha256": before, "N": n,
              "genes_before": len(genes), "p": len(retained), "zeros_before": zero_count,
              "genes_removed": int((~keep).sum()),
              "class_counts": dict(zip(names.tolist(), counts.astype(int).tolist())),
              "filter": "remove every gene with any exact zero across all rows",
              "transform": "float64 row closure; no replacement needed after zero filtering",
              "labels_used_for_fitting": False, "X_float64_sha256": array_sha256(X),
              "sample_order": "unchanged CSV row order; no sample identifiers available"}
    return X, np.asarray(labels, dtype=str), retained, record


def read_saved_parameters(model_dir, genes):
    model_dir = Path(model_dir)
    hashes = {name: sha256(model_dir / name) for name in MODEL_FILES}
    alpha_frame = pd.read_csv(model_dir / "alpha_hat.csv")
    mu_frame = pd.read_csv(model_dir / "mu_hat.csv")
    if list(alpha_frame.columns) != list(genes) or list(mu_frame.columns) != list(genes):
        raise ValueError("Archived parameter columns differ from the retained gene order")
    alpha, mu = alpha_frame.to_numpy(dtype=float), mu_frame.to_numpy(dtype=float)
    pi_frame, tau_frame = (pd.read_csv(model_dir / name) for name in ("pi_hat.csv", "s_hat.csv"))
    if (list(pi_frame.columns) != ["Cluster", "pi_hat"]
            or list(tau_frame.columns) != ["Cluster", "s_hat"]
            or pi_frame.Cluster.tolist() != tau_frame.Cluster.tolist()):
        raise ValueError("Unexpected archived parameter layout")
    pi, tau = pi_frame.pi_hat.to_numpy(dtype=float), tau_frame.s_hat.to_numpy(dtype=float)
    if alpha.shape != (2, len(genes)) or mu.shape != alpha.shape or pi.shape != (2,) or tau.shape != (2,):
        raise ValueError("This pilot requires the archived K=2 model")
    for value in (alpha, mu, pi, tau):
        if not np.all(np.isfinite(value)) or np.any(value <= 0):
            raise ValueError("Archived parameters must be positive and finite")
    if (not np.isclose(pi.sum(), 1., atol=1e-12, rtol=0)
            or not np.allclose(alpha.sum(1), tau, atol=1e-8, rtol=1e-12)
            or not np.allclose(alpha / tau[:, None], mu, atol=1e-13, rtol=1e-10)):
        raise ValueError("Archived alpha, mean, precision and weights are inconsistent")
    if hashes != {name: sha256(model_dir / name) for name in MODEL_FILES}:
        raise ValueError("Archived parameter files changed during preparation")
    return pi, alpha, mu, tau, hashes


def _freeze_sources(run):
    files = sorted((REPOSITORY / "revision").glob("*.py"))
    files += sorted((REPOSITORY / "sim_dmm").glob("*.py"))
    files += sorted((REPOSITORY / "tests").glob("test_realdata*.py"))
    files += [REPOSITORY / "revision/hpc_realdata_pilot.slurm"]
    required = ["realdata_information.py", "realdata_fitting.py", "realdata_inference.py"]
    for name in required:
        if not (REPOSITORY / "revision" / name).is_file():
            raise ValueError(f"Required source is not ready: {name}")
    for path in files:
        target = run / "source" / path.relative_to(REPOSITORY)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)


def _finish_bundle(run, tasks, *, validation_only):
    config = {"schema": SCHEMA, "validation_only": validation_only, "tasks": tasks,
              "pilot_only": True, "n_starts": 2, "start_policy": ["saved_parameters", "fresh_data_derived"],
              "seed_namespace": [20261126, 91000], "global_tests": False,
              "restricted_fits": False, "K_grid": False, "comparators": False,
              "precision_correction": False, "bootstrap": False,
              "resources": {"cpus": 1, "memory_mib": 16384, "wall_minutes": 60,
                            "max_seconds": MAX_SECONDS, "max_concurrent": 2,
                            "max_working_bytes": 10 * 1024**3},
              "fit": {"em_max_iter": 100, "polish_max_iter": 1000, "gradient_tolerance": 1e-5}}
    write_json(run / "configuration.json", config)
    _freeze_sources(run)
    for name in ("results", "logs"):
        (run / name).mkdir()
    manifest = {"schema": SCHEMA, "files": {str(path.relative_to(run)): sha256(path)
                for path in sorted(run.rglob("*")) if path.is_file()},
                "note": "Hashes bind frozen sources, processed inputs and unchanged archived parameter copies."}
    write_json(run / "frozen_manifest.json", manifest)
    return run


def _save_arrays(destination, X, labels, genes, pi, alpha):
    destination.mkdir(parents=True)
    for name, value in (("X", X), ("labels", labels), ("genes", genes), ("saved_pi", pi), ("saved_alpha", alpha)):
        with (destination / f"{name}.npy").open("xb") as handle:
            np.save(handle, value, allow_pickle=False)


def prepare(*, run_id=None, project_root=None):
    """Prepare only; calling this function cannot evaluate or fit a model."""
    project = Path(project_root) if project_root else REPOSITORY.parent
    run = create_run("realdata-pilot-v1", run_id)
    tasks = []
    for index, expected in enumerate(DATASETS):
        name = expected["name"]
        raw = project / "real_data" / f"tcga_{name}_filtered.csv"
        if sha256(raw) != expected["raw_sha256"]:
            raise ValueError(f"{name}: source CSV does not match the approved archive")
        X, labels, genes, preprocessing = preprocess_csv(raw)
        for key in ("N", "p", "class_counts", "raw_sha256"):
            if preprocessing[key] != expected[key]:
                raise ValueError(f"{name}: unexpected {key}")
        model = project / "real_data/real_data/out" / name / "model"
        pi, alpha, mu, tau, model_hashes = read_saved_parameters(model, genes)
        destination = run / "inputs" / name
        _save_arrays(destination, X, labels, genes, pi, alpha)
        archive = destination / "archived_parameters"
        archive.mkdir()
        for filename in MODEL_FILES:
            shutil.copyfile(model / filename, archive / filename)
            if sha256(archive / filename) != model_hashes[filename]:
                raise ValueError("Archived parameter copy hash mismatch")
        preprocessing["saved_parameter_sources"] = {str((model / f).resolve()): h for f, h in model_hashes.items()}
        write_json(destination / "preprocessing.json", preprocessing)
        tasks.append({**expected, "task": index, "input_directory": f"inputs/{name}",
                      "X_float64_sha256": preprocessing["X_float64_sha256"],
                      "X_npy_sha256": sha256(destination / "X.npy"),
                      "saved_parameter_sha256": model_hashes,
                      "seed": int(np.random.SeedSequence([20261126, 91000, index]).generate_state(1)[0])})
    return _finish_bundle(run, tasks, validation_only=False)


def prepare_synthetic_fixture(destination, X, labels, pi, alpha):
    """Small synthetic test fixture only; never accepts real-data dimensions."""
    X, labels, pi, alpha = map(np.asarray, (X, labels, pi, alpha))
    if X.ndim != 2 or not 2 <= X.shape[0] <= 300 or not 2 <= X.shape[1] <= 20:
        raise ValueError("Synthetic fixtures require N<=300 and p<=20")
    if labels.shape != (len(X),) or pi.shape != (2,) or alpha.shape != (2, X.shape[1]):
        raise ValueError("Invalid synthetic fixture dimensions")
    run = Path(destination)
    run.mkdir(exist_ok=False)
    genes = np.asarray([f"synthetic_gene_{j}" for j in range(X.shape[1])])
    inputs = run / "inputs/synthetic"
    _save_arrays(inputs, X.astype(float), labels.astype(str), genes, pi.astype(float), alpha.astype(float))
    task = {"task": 0, "name": "synthetic", "N": len(X), "p": X.shape[1], "K": 2,
            "input_directory": "inputs/synthetic", "synthetic_only": True, "seed": 91000,
            "X_float64_sha256": array_sha256(X), "X_npy_sha256": sha256(inputs / "X.npy")}
    return _finish_bundle(run, [task], validation_only=True)


def verify_bundle(run):
    run = Path(run).resolve()
    manifest = json.loads((run / "frozen_manifest.json").read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unrecognized frozen manifest")
    required = {"configuration.json", "source/revision/realdata_worker.py", "source/revision/realdata_runner.py",
                "source/revision/realdata_fitting.py", "source/revision/realdata_information.py"}
    if not required.issubset(manifest.get("files", {})):
        raise ValueError("Incomplete frozen manifest")
    for relative, digest in manifest["files"].items():
        path = relative_file(run, relative)
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Frozen file integrity failure: {relative}")
    return json.loads((run / "configuration.json").read_text())


def status(run):
    run = Path(run)
    config = json.loads((run / "configuration.json").read_text())
    rows = []
    for spec in config["tasks"]:
        directory = run / "results" / f"task-{spec['task']:03d}"
        path = directory / "result.json"
        if not path.exists():
            path = directory / "progress.json"
        record = json.loads(path.read_text()) if path.exists() else {"status": "not_started"}
        rows.append({"task": spec["task"], "dataset": spec["name"],
                     **{k: record[k] for k in ("status", "stage", "elapsed_seconds", "scientific_success", "reason", "updated_utc") if k in record}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--run-id")
    for name in ("verify", "status"):
        sub.add_parser(name).add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(run_id=args.run_id))
    elif args.command == "verify":
        verify_bundle(args.run_dir)
        print("Frozen sources and inputs verified")
    else:
        print(json.dumps(status(args.run_dir), indent=2))


if __name__ == "__main__":
    main()
