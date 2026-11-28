"""Fresh paired datasets at independently calibrated, frozen separation.

The engineering pilot and production use disjoint 128-bit data-seed domains.
No fitted-method results enter the DGP, its calibration, or task generation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .benchmark_design import sample_with_labels
from .likelihood import validate_parameters
from .records import REPOSITORY


FROZEN_DESIGN = REPOSITORY / "configs/moderate_design.json"
FROZEN_DESIGN_SHA256 = "3394f067a469df2f867f764155245baae5bdede2f37bb2a7ba4b81059bb6fa56"
DATA_NAMESPACE = 971205
FIT_NAMESPACE = 971206
DENSITY_NAMESPACE = 971207
REPETITIONS = {"pilot": 10, "production": 100}
SEPARATION = {1: .278125, 2: .2359375}


def load_design(path=FROZEN_DESIGN):
    """Require the pre-existing calibration artifact byte for byte."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_DESIGN_SHA256:
        raise ValueError("Frozen calibration design SHA256 mismatch")
    design = json.loads(raw)
    if design.get("selection_source") != "calibration only":
        raise ValueError("Separation must be selected using calibration only")
    if len(design.get("scenarios", [])) != 2:
        raise ValueError("Exactly the frozen S1/S2 cells are required")
    for scenario, row in enumerate(design["scenarios"], 1):
        if (row["scenario"], row["N"], row["K"], row["p"], row["lambda"]) != (
                scenario, 500, {1: 3, 2: 4}[scenario], {1: 3, 2: 5}[scenario], SEPARATION[scenario]):
            raise ValueError("Calibration design does not match the approved moderate cells")
        validate_parameters(row["pi"], row["alpha"])
    return design


def seed(namespace, profile, cell, replicate, *, bits=128):
    if namespace not in (DATA_NAMESPACE, FIT_NAMESPACE, DENSITY_NAMESPACE):
        raise ValueError("Unknown moderate-benchmark seed namespace")
    if profile not in REPETITIONS or cell not in (0, 1):
        raise ValueError("Unknown profile or scenario cell")
    if isinstance(replicate, bool) or not 0 <= replicate < REPETITIONS[profile]:
        raise ValueError("Replicate lies outside the frozen stage")
    if bits not in (32, 128):
        raise ValueError("Only 32- or 128-bit seeds are defined")
    words = np.random.SeedSequence([20261126, namespace, int(profile == "production"),
                                   cell, replicate]).generate_state(bits // 32)
    return sum(int(value) << (32 * index) for index, value in enumerate(words))


def make_tasks(profile="pilot", frozen_design=FROZEN_DESIGN):
    if profile not in REPETITIONS:
        raise ValueError("profile must be pilot or production")
    design = load_design(frozen_design)
    tasks = []
    for cell, row in enumerate(design["scenarios"]):
        for replicate in range(REPETITIONS[profile]):
            task = {"id": f"{len(tasks):05d}", "cell": cell, "scenario": row["scenario"],
                    "n": row["N"], "p": row["p"], "K": row["K"],
                    "separation": "calibrated-moderate", "lambda": row["lambda"],
                    "profile": profile, "replicate": replicate,
                    "data_seed": seed(DATA_NAMESPACE, profile, cell, replicate),
                    "fit_seed": seed(FIT_NAMESPACE, profile, cell, replicate, bits=32),
                    "pi": row["pi"], "alpha": row["alpha"], "reused_source": None,
                    "calibration_design_sha256": FROZEN_DESIGN_SHA256,
                    "included_in_production": profile == "production"}
            validate_task(task)
            tasks.append(task)
    return tasks


def validate_task(task):
    scenario = task["scenario"]
    if scenario not in (1, 2) or task["cell"] != scenario - 1:
        raise ValueError("Only the two calibrated scenario cells are allowed")
    if (task["n"], task["K"], task["p"], task["separation"], task["lambda"]) != (
            500, {1: 3, 2: 4}[scenario], {1: 3, 2: 5}[scenario],
            "calibrated-moderate", SEPARATION[scenario]):
        raise ValueError("Task lies outside the frozen moderate-separation design")
    if task["calibration_design_sha256"] != FROZEN_DESIGN_SHA256 or task["reused_source"] is not None:
        raise ValueError("All new datasets require the frozen calibration design")
    if task["included_in_production"] != (task["profile"] == "production"):
        raise ValueError("Engineering pilot observations must be excluded from production")
    for key, namespace, bits in (("data_seed", DATA_NAMESPACE, 128), ("fit_seed", FIT_NAMESPACE, 32)):
        if task[key] != seed(namespace, task["profile"], task["cell"], task["replicate"], bits=bits):
            raise ValueError(f"Task {key} does not match its frozen independent namespace")
    pi, alpha = validate_parameters(task["pi"], task["alpha"])
    if alpha.shape != (task["K"], task["p"]):
        raise ValueError("Parameter dimensions differ from the task")
    # Validate the actual DGP, even when reconstruction occurs from a frozen
    # source tree without access to the original calibration directory.
    from .separation_calibration import parameters
    expected_pi, expected_alpha = parameters(scenario, task["lambda"])
    if not np.array_equal(pi, expected_pi) or not np.array_equal(alpha, expected_alpha):
        raise ValueError("Task parameters differ from the calibrated DGP")


def reconstruct(task):
    validate_task(task)
    return sample_with_labels(task["n"], task["pi"], task["alpha"], task["data_seed"])
