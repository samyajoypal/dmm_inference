"""Deterministic local polishing for the original three-part power study.

This does not change the null, the likelihood, safeguard bounds, labels or
stationarity criterion. All existing restrictions are linear in the raw
inference coordinates (eta, alpha), so Newton steps in their null space use
the exact restricted Hessian. There is no nonlinear-map Hessian approximation.
Boundary points and nonpositive tangent information are deliberately refused.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, null_space

from .fitting import (ReferenceFit, _Parameterisation, _diagnostics,
                      _validate_hypothesis, constraint_jacobian)
from .likelihood import (evaluate, parameters_from_theta, theta_from_parameters,
                         validate_data, validate_parameters)


def polish_reference(X, K, *, initial, hypothesis="unrestricted", component=0,
                     max_steps=30, gradient_tolerance=1e-5):
    """Polish one saved feasible interior candidate; return a ReferenceFit.

    This bounded attempt is limited to p=3, K in {2,3}, n<=3000. Newton
    directions use B' I B with H B=0, and backtracking preserves positivity
    and the original fitter's safeguards. The likelihood must increase except
    for at most eight floating-point epsilons times its scale, permitted only
    when the information-standardised tangent score strictly improves. Each
    accepted step and any tiny objective decrease are recorded explicitly.

    This is local refinement, not evidence of a global likelihood maximum.
    In particular a successful output does not invalidate evidence of a
    higher failed/boundary candidate in the caller's other starts.
    """
    X = validate_data(X, K)
    _validate_hypothesis(K, hypothesis, component)
    if K not in (2, 3) or X.shape[1] != 3 or len(X) > 3000:
        raise ValueError("Power polishing is limited to K=2 or 3, p=3, n<=3000")
    if (isinstance(max_steps, (bool, np.bool_)) or not isinstance(max_steps, (int, np.integer))
            or not 1 <= max_steps <= 100):
        raise ValueError("max_steps must be an integer between 1 and 100")
    if not np.isfinite(gradient_tolerance) or gradient_tolerance <= 0:
        raise ValueError("gradient_tolerance must be positive and finite")
    pi, alpha = validate_parameters(*initial)
    if alpha.shape != (K, 3):
        raise ValueError("Initial parameters have incompatible dimensions")
    pi, alpha = pi.copy(), alpha.copy()
    mapping = _Parameterisation(K, 3, hypothesis, component)
    H = constraint_jacobian(K, 3, hypothesis, component)
    target = np.ones(3) if hypothesis == "T4" else np.zeros(len(H))
    theta = theta_from_parameters(pi, alpha)
    residual = lambda value: float(np.max(np.abs(H @ value - target))) if len(H) else 0.0
    if residual(theta) > 1e-8:
        raise ValueError("Polishing requires an already feasible null candidate")
    B = null_space(H) if len(H) else np.eye(theta.size)

    def assess(value):
        p, a = parameters_from_theta(value, K, 3)
        z = mapping.encode(p, a)
        if any(not low <= v <= high for v, (low, high) in zip(z, mapping.bounds)):
            raise ValueError("Parameters lie outside reference optimisation safeguards")
        _, _, J = mapping.decode(z)
        ev = evaluate(X, p, a)
        diagnostics = _diagnostics(ev, J, z, mapping, gradient_tolerance)
        return p, a, z, ev, diagnostics

    pi, alpha, z, ev, diagnostics = assess(theta)
    initial_ll = ev.log_likelihood
    trajectory = []
    message = "initial candidate already satisfies unchanged diagnostics"
    for iteration in range(max_steps):
        norm, _, boundary, stationary, _ = diagnostics
        if boundary or norm is None:
            message = "refused boundary or nonpositive tangent information"
            break
        if stationary:
            break
        projected_score = B.T @ ev.score
        projected_information = B.T @ ev.information @ B
        try:
            factor = cho_factor(projected_information, lower=True, check_finite=True)
            direction = B @ cho_solve(factor, projected_score)
        except (np.linalg.LinAlgError, ValueError):
            message = "refused nonpositive exact restricted information"
            break
        slope = float(ev.score @ direction)
        if not np.isfinite(slope) or slope <= 0 or not np.all(np.isfinite(direction)):
            message = "no finite ascent direction"
            break
        roundoff = 8 * np.finfo(float).eps * max(1.0, abs(ev.log_likelihood))
        accepted = None
        for backtrack in range(40):
            fraction = 0.5 ** backtrack
            candidate_theta = theta + fraction * direction
            if residual(candidate_theta) > 1e-8:
                continue
            try:
                candidate = assess(candidate_theta)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
            _, _, _, new_ev, new_diagnostics = candidate
            new_norm, _, new_boundary, _, _ = new_diagnostics
            if new_boundary or new_norm is None:
                continue
            difference = float(new_ev.log_likelihood - ev.log_likelihood)
            armijo = difference >= 1e-4 * fraction * slope
            rounded = difference >= -roundoff and new_norm < norm
            if armijo or rounded:
                accepted = (candidate_theta, candidate)
                trajectory.append({"step": iteration + 1, "fraction": fraction,
                    "log_likelihood": new_ev.log_likelihood,
                    "log_likelihood_change": difference,
                    "roundoff_allowance": roundoff,
                    "accepted_by_roundoff_rule": not armijo,
                    "gradient_norm": new_norm})
                break
        if accepted is None:
            message = "backtracking could not improve the feasible candidate"
            break
        theta, (pi, alpha, z, ev, diagnostics) = accepted
        message = "raw-coordinate constrained Newton polishing"
    else:
        message = "polishing step limit reached"

    norm, transformed_norm, boundary, stationary, reason = diagnostics
    constraint_residual = residual(theta)
    success = bool(stationary and constraint_residual <= 1e-8 and np.isfinite(ev.log_likelihood))
    record = {
        "start": 0, "seed": None, "source": "saved_candidate_raw_nullspace_newton",
        "initial_permutation": list(range(K)),
        "parameters": {"pi": pi.tolist(), "alpha": alpha.tolist()},
        "active_safeguards": [
            {"coordinate": j, "value": float(v), "lower": low, "upper": high}
            for j, (v, (low, high)) in enumerate(zip(z, mapping.bounds))
            if v <= low + 1e-6 or v >= high - 1e-6],
        "initial_log_likelihood": initial_ll, "log_likelihood": ev.log_likelihood,
        "optimizer_success": success, "success": success,
        "gradient_norm": norm, "transformed_gradient_norm": transformed_norm,
        "constraint_residual": constraint_residual, "boundary_hit": boundary,
        "n_iter": len(trajectory), "message": message, "diagnostic_reason": reason,
        "polishing_trajectory": trajectory,
        "gradient_tolerance": float(gradient_tolerance),
    }
    return ReferenceFit(pi, alpha, ev.log_likelihood, ev.score, ev.information,
                        ev.responsibilities, success, norm, constraint_residual,
                        len(trajectory), [record], hypothesis, component,
                        transformed_norm, boundary, message, reason, tuple(range(K)))
