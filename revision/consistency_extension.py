"""Portable N=100/200 extension of the unchanged Scenario 1 design."""
from __future__ import annotations

import copy
from collections import defaultdict

import numpy as np

from sim_dmm.scenarios import make_scenarios
from .campaign_design import validate_task
from .campaign_summary import summarise_estimation
from .opg_supplement import summarise_records


def make_tasks():
    """Return the 200 production tasks, with the recorded data and fit seeds."""
    scenario = make_scenarios()[0]
    tasks = []
    for n in (100, 200):
        for replicate in range(100):
            data_seed = int(np.random.SeedSequence(
                [20261203, 910, 2, n, replicate]).generate_state(1)[0])
            fit_seed = int(np.random.SeedSequence(
                [20261203, 911, 2, n, replicate]).generate_state(1)[0])
            task = {
                "id": f"{len(tasks):05d}", "kind": "consistency", "scenario": 1,
                "n": n, "K": 3, "p": 3, "replicate": replicate,
                "hypothesis": None, "component": 0, "effect": None,
                "design": "legacy", "phase": "production",
                "data_seed": data_seed, "fit_seed": fit_seed,
                "pi": scenario.pi.tolist(), "alpha": scenario.alpha.tolist(),
                "regularity_note": None,
                "extension_note": "Original Scenario-1 DGP; fresh N100/200 samples. Pilot excluded.",
            }
            validate_task(task)
            tasks.append(task)
    if len({t["data_seed"] for t in tasks}) != 200:
        raise ValueError("Production data seeds are not unique")
    return tasks


def summarise_attempts(raw, paired):
    """Keep every attempted dataset when a fit or paired evaluation fails."""
    if len(raw) != len(paired) or not raw:
        raise ValueError("Need one paired record for every attempted task")
    if any(r["task"] != p["task"] for r, p in zip(raw, paired)):
        raise ValueError("Raw and paired task definitions differ")
    if all("opg" in p and "louis" in p for p in paired):
        result = summarise_records(paired)
    else:
        groups = defaultdict(list)
        for r, p in zip(raw, paired):
            groups[r["task"]["n"]].append((r, p))
        cells = []
        for n, rows in sorted(groups.items()):
            opg_rows = []
            for r, p in rows:
                estimates = p.get("opg")
                if estimates is None:
                    estimates = copy.deepcopy(r.get("estimates") or {})
                    estimates.update({
                        "valid_inference": False, "valid_transformed_intervals": False,
                        "se": None, "raw_lower": None, "raw_upper": None,
                        "transformed_lower": None, "transformed_upper": None,
                        "inference_error": p.get("error", "paired evaluation unavailable"),
                    })
                opg_rows.append({"task": r["task"], "estimates": estimates})
            methods = {
                "louis": summarise_estimation([r for r, _ in rows]),
                "opg": summarise_estimation(opg_rows),
            }
            for method in methods.values():
                for parameter in method["parameters"]:
                    sd, se = parameter["emp_se"], parameter["mean_se"]
                    parameter["mean_se_over_empirical_sd"] = (
                        se / sd if se is not None and sd is not None and sd > 0 else None)
            cells.append({"kind": "consistency", "scenario": 1, "n": n,
                          "K": 3, "p": 3, "attempted": len(rows), "methods": methods})
        result = {"datasets": len(raw), "cells": cells,
                  "all_samples_sha256_verified": False,
                  "all_point_estimates_unchanged": False}
    result.update({
        "new_datasets": len(raw), "refits": 0,
        "paired_replay_failures": sum("opg" not in p for p in paired),
        "valid_point_estimates": sum(bool((r.get("estimates") or {}).get("valid_point_estimate")) for r in raw),
        "valid_louis_inference": sum(bool((r.get("estimates") or {}).get("valid_inference")) for r in raw),
        "valid_opg_inference": sum(bool((p.get("opg") or {}).get("valid_inference")) for p in paired),
    })
    return result
