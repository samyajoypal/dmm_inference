"""Approved v2 paired comparison design, with exact historical sample reuse."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from sim_dmm.scenarios import make_scenarios
from .records import REPOSITORY


ORIGINAL_RUN = REPOSITORY / "revision_runs/campaign-submission-full-stage3"
CELLS = ((1, 500, "original", 400), (1, 1000, "original", 500),
         (2, 3000, "original", 100), (2, 500, "original", None),
         (1, 500, "reduced", None), (2, 500, "reduced", None))


def sample_with_labels(n, pi, alpha, seed):
    """Reproduce historical_sample byte-for-byte and retain generating labels."""
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.asarray(pi) / np.sum(pi))
    blocks, labels = [], []
    for k, count in enumerate(counts):
        if count:
            component_seed = int(rng.integers(0, 2**32 - 1))
            blocks.append(np.random.RandomState(component_seed).dirichlet(alpha[k], size=count))
            labels.append(np.full(count, k, dtype=np.int64))
    order = rng.permutation(n)
    return np.vstack(blocks)[order], np.concatenate(labels)[order]


def sample_hash(X):
    return hashlib.sha256(np.asarray(X, dtype="<f8").tobytes(order="C")).hexdigest()


def make_tasks(profile="pilot", original_run=ORIGINAL_RUN):
    if profile not in ("pilot", "production"):
        raise ValueError("profile must be pilot or production")
    repetitions = 3 if profile == "pilot" else 100
    scenarios = make_scenarios()
    tasks = []
    for cell, (number, n, separation, original_offset) in enumerate(CELLS):
        scenario = scenarios[number-1]
        pi, alpha = scenario.pi.copy(), scenario.alpha.copy()
        if separation == "reduced":
            tau = alpha.sum(axis=1)
            mu = alpha / tau[:, None]
            centre = pi @ mu
            alpha = (centre + .15*(mu-centre)) * tau[:, None]
        for replicate in range(repetitions):
            data_seed = int(np.random.SeedSequence([20261125, 62, int(profile == "pilot"), cell, replicate]).generate_state(1)[0])
            source = None
            if profile == "production" and original_offset is not None:
                path = Path(original_run) / "replicates" / f"{original_offset+replicate:05d}.json"
                old = json.loads(path.read_text())
                oldtask = old["task"]
                if (oldtask["scenario"] != number or oldtask["n"] != n
                        or oldtask["replicate"] != replicate
                        or not np.array_equal(oldtask["pi"], pi)
                        or not np.array_equal(oldtask["alpha"], alpha)):
                    raise ValueError(f"Original task differs from the approved reuse design: {path}")
                data_seed = oldtask["data_seed"]
                source = {"path": str(path), "record_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "data_sha256": old["data_sha256"],
                          "saved_pi": old["full"]["pi"], "saved_alpha": old["full"]["alpha"],
                          "saved_log_likelihood": old["full"]["log_likelihood"]}
            task = {"id": f"{len(tasks):05d}", "cell": cell, "scenario": number,
                    "n": n, "p": alpha.shape[1], "K": len(pi), "separation": separation,
                    "profile": profile, "replicate": replicate, "data_seed": data_seed,
                    "fit_seed": int(np.random.SeedSequence([20261125, 63, int(profile == "pilot"), cell, replicate]).generate_state(1)[0]),
                    "pi": pi.tolist(), "alpha": alpha.tolist(), "reused_source": source}
            validate_task(task)
            tasks.append(task)
    return tasks


def validate_task(task):
    if (task["scenario"], task["n"], task["separation"]) not in [c[:3] for c in CELLS]:
        raise ValueError("Task lies outside the approved low-dimensional benchmark")
    if task["p"] not in (3, 5) or task["K"] not in (3, 4):
        raise ValueError("Benchmark DGP must use original S1/S2 dimensions")
    if (task["K"], task["p"]) != {1: (3, 3), 2: (4, 5)}[task["scenario"]]:
        raise ValueError("Scenario-specific K and p do not agree")
    from .likelihood import validate_parameters
    pi, alpha = validate_parameters(task["pi"], task["alpha"])
    if alpha.shape != (task["K"], task["p"]):
        raise ValueError("DGP parameter shapes do not agree with the task")
    if task["profile"] not in ("pilot", "production"):
        raise ValueError("Unknown profile")
    if task["profile"] == "pilot" and task["reused_source"] is not None:
        raise ValueError("Technical pilot must use separate generated datasets")


def reconstruct(task):
    validate_task(task)
    X, labels = sample_with_labels(task["n"], task["pi"], task["alpha"], task["data_seed"])
    source = task["reused_source"]
    if source and sample_hash(X) != source["data_sha256"]:
        raise ValueError("Reused sample SHA256 does not match the accepted campaign")
    return X, labels
