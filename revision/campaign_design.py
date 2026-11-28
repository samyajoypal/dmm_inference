"""Frozen designs for the original simulation campaign and separate repairs.

The 8,000 original-design datasets preserve their historical seeds and DGPs.
Null-centred T1/T2 power arms are additional, explicitly labelled experiments.
No TCGA, unknown-K, or new high-dimensional experiment is included.
"""

from collections import Counter

import numpy as np

from sim_dmm.scenarios import make_scenarios
from .hypotheses import generating_parameters, linear_constraint
from .likelihood import theta_from_parameters


EFFECTS = (0., .25, .5, .75, 1., 1.25)
HYPOTHESES = ("T1", "T2", "T3", "T4")
SETTINGS = {"n_starts": 5, "max_iter": 1000, "gradient_tolerance": 1e-5,
            "em_max_iter": 200, "em_tol": 1e-6, "em_timeout_seconds": 120,
            "task_timeout_seconds": 300, "levels": [.01, .05, .1],
            "confidence_level": .95}


def historical_dgp(hypothesis, *, mode, effect=0.):
    sc = make_scenarios()[0]
    order = np.argsort(-sc.pi)
    pi, alpha = sc.pi[order].copy(), sc.alpha[order].copy()
    component = 1 if hypothesis == "T4" else 0
    if hypothesis not in HYPOTHESES or mode not in ("size", "power"):
        raise ValueError("Unsupported historical hypothesis or mode")
    if mode == "size":
        return (*generating_parameters(pi, alpha, hypothesis, component=component), component)
    if hypothesis == "T1":
        alpha[0] *= 1 + effect
    elif hypothesis == "T2":
        pi[0] += effect
        pi[1] -= effect
        pi = np.clip(pi, 1e-6, None)
        pi /= pi.sum()
    else:
        pi, alpha = generating_parameters(pi, alpha, hypothesis, effect=effect, component=component)
    return pi, alpha, component


def validate_task(task):
    """Guard the authorised original dimensional scope even for loaded JSON."""
    for key, lower, upper in (("n", 1, 10000), ("K", 2, 5), ("p", 2, 20)):
        value = task[key]
        if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
            raise ValueError(f"Campaign {key} must be an integer in [{lower}, {upper}]")
    if task["n"] > 5000 and (task["kind"] != "consistency" or task["p"] != 3 or task["K"] != 3):
        raise ValueError("N>5000 is reserved for the original p=3 consistency experiment")
    if task["kind"] not in ("estimation", "consistency", "size", "power", "curve"):
        raise ValueError("Unknown campaign experiment")
    if task["design"] not in ("legacy", "null_centred"):
        raise ValueError("Unknown design label")
    pi, alpha = np.asarray(task["pi"]), np.asarray(task["alpha"])
    if (pi.shape != (task["K"],) or alpha.shape != (task["K"], task["p"])
            or not np.all(np.isfinite(pi)) or not np.all(np.isfinite(alpha))
            or np.any(pi <= 0) or np.any(alpha <= 0) or not np.isclose(pi.sum(), 1)):
        raise ValueError("Invalid campaign DGP")
    if task["kind"] == "size" or (task["design"] == "null_centred" and task["effect"] == 0):
        constraint = linear_constraint(task["K"], task["p"], task["hypothesis"], task["component"])
        if np.max(np.abs(constraint.residual(theta_from_parameters(pi, alpha)))) > 1e-9:
            raise ValueError("Null-generating campaign design violates its restriction")


def make_tasks(*, profile="full", include_null_centred=True):
    if profile not in ("full", "preflight"):
        raise ValueError("profile must be full or preflight")
    tasks = []

    def append_cell(kind, scenario, n, pi, alpha, repetitions, seed_offset,
                    hypothesis=None, component=0, effect=None, design="legacy"):
        for replicate in range(repetitions if profile == "full" else 1):
            index = len(tasks)
            # Stable fit seeds depend on the cell and replicate, not queue order.
            code = ("estimation", "consistency", "size", "power", "curve").index(kind)
            hcode = HYPOTHESES.index(hypothesis) + 1 if hypothesis else 0
            sequence = [20261125, code, scenario, n, hcode, int(round((effect or 0)*10000)),
                        int(design == "null_centred"), replicate]
            fit_seed = int(np.random.SeedSequence(sequence).generate_state(1)[0])
            task = {"id": f"{index:05d}", "kind": kind, "scenario": scenario,
                    "n": n, "K": len(pi), "p": alpha.shape[1], "replicate": replicate,
                    "hypothesis": hypothesis, "component": component, "effect": effect,
                    "design": design, "data_seed": int(scenario + seed_offset + replicate),
                    "fit_seed": fit_seed, "pi": pi.tolist(), "alpha": alpha.tolist(),
                    "regularity_note": ("Near-empty generating component: regular fixed-K test interpretation is unreliable"
                                        if np.min(pi) < 1e-4 else None)}
            validate_task(task)
            tasks.append(task)

    for number, sc in enumerate(make_scenarios(), 1):
        append_cell("estimation", number, 3000, sc.pi, sc.alpha, 100, 10000)
    sc = make_scenarios()[0]
    for n in (500, 1000, 5000, 10000):
        append_cell("consistency", 1, n, sc.pi, sc.alpha, 100, 50000 + 1000*n)
    for hypothesis in HYPOTHESES:
        pi, alpha, component = historical_dgp(hypothesis, mode="size")
        append_cell("size", 1, 3000, pi, alpha, 300, 90000, hypothesis, component)
        pi, alpha, component = historical_dgp(hypothesis, mode="power", effect=.3)
        append_cell("power", 1, 3000, pi, alpha, 300, 90000, hypothesis, component, .3)
        for j, effect in enumerate(EFFECTS):
            pi, alpha, component = historical_dgp(hypothesis, mode="power", effect=effect)
            append_cell("curve", 1, 3000, pi, alpha, 200, 70000 + 100000*j,
                        hypothesis, component, effect)
    if include_null_centred:
        order = np.argsort(-sc.pi)
        for hypothesis in ("T1", "T2"):
            pi, alpha = generating_parameters(sc.pi[order], sc.alpha[order], hypothesis, effect=.3)
            append_cell("power", 1, 3000, pi, alpha, 300, 90000, hypothesis, 0, .3, "null_centred")
            for j, effect in enumerate(EFFECTS):
                pi, alpha = generating_parameters(sc.pi[order], sc.alpha[order], hypothesis, effect=effect)
                append_cell("curve", 1, 3000, pi, alpha, 200, 70000 + 100000*j,
                            hypothesis, 0, effect, "null_centred")
    return tasks


def configuration(tasks, *, profile, workers):
    if isinstance(workers, bool) or not 1 <= workers <= 4:
        raise ValueError("Use one to four single-threaded workers")
    return {"profile": profile, "tasks": len(tasks), "workers": workers, "settings": SETTINGS,
            "counts_by_design": dict(Counter(t["design"] for t in tasks)),
            "counts_by_kind": dict(Counter(t["kind"] for t in tasks)),
            "scope": "Original simulation study; p<=20,K<=5. No real data or new high-dimensional studies.",
            "estimator": "Historical meanprecision baseline, followed by validated direct likelihood optimisation with multiple starts and exact null restrictions",
            "intervals": "Raw-scale intervals for historical comparison; separate marginal log/logit sensitivity, not manuscript multivariate ALR intervals",
            "power_designs": "Preserve original DGPs; additional null-centred T1/T2 arms use new exponential/logit effect scales and are never called paired corrections",
            "invalid_results": "Retain failures, timeouts, indefinite information and denominators; do not replace p-values or condition silently on success",
            "label_definition": "Component-specific tests refer locally to the restriction-bearing fitted-null slot; truth is used only for post-fit estimation summaries"}
