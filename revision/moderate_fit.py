"""Bounded continuation of our own failed interior starts; no native changes.

The original five starts, parameters and diagnostics are retained. Only a start
that fails the existing point/inference checks and is not at a numerical bound
can receive at most two additional passes. No truth, K-selection result or
comparison ranking is used. Original benchmark outputs remain immutable.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.optimize import minimize

from . import benchmark_core as core
from .fitting import _Parameterisation
from .inference import covariance_from_information
from .likelihood import evaluate, parameters_from_theta, theta_from_parameters

MAX_CONTINUATIONS = 2
MAX_NEWTON_STEPS = 60


def polish(X, pi, alpha):
    """Refine until both unchanged point and SE score checks pass."""
    K, p = alpha.shape
    theta = theta_from_parameters(pi, alpha)
    trajectory = []
    for _ in range(MAX_NEWTON_STEPS):
        ev, diagnostic = core.point_diagnostics(X, pi, alpha)
        norm = diagnostic['whitened_score_norm']
        if diagnostic['boundary_hit'] or norm is None:
            break
        if diagnostic['point_valid'] and diagnostic['covariance_valid']:
            break
        covariance = covariance_from_information(ev.information)
        direction = covariance @ ev.score
        slope = float(ev.score @ direction)
        if slope <= 0 or not np.all(np.isfinite(direction)):
            break
        accepted = False
        for j in range(35):
            fraction = .5 ** j
            trial = theta + fraction * direction
            try:
                next_pi, next_alpha = parameters_from_theta(trial, K, p)
                next_ev, next_diagnostic = core.point_diagnostics(X, next_pi, next_alpha)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                continue
            change = float(next_ev.log_likelihood - ev.log_likelihood)
            rounding = 8 * np.finfo(float).eps * max(1., abs(ev.log_likelihood))
            next_norm = next_diagnostic['whitened_score_norm']
            if (not next_diagnostic['boundary_hit'] and next_norm is not None
                    and (change >= 1e-4 * fraction * slope
                         or (change >= -rounding and next_norm < norm))):
                theta, pi, alpha = trial, next_pi, next_alpha
                trajectory.append({'fraction': fraction, 'log_likelihood_change': change,
                                   'roundoff_allowance': rounding,
                                   'whitened_score_norm': next_norm})
                accepted = True
                break
        if not accepted:
            break
    return pi, alpha, trajectory


def continue_start(X, start):
    if 'pi' not in start or 'alpha' not in start or start.get('boundary_hit'):
        return start
    if start.get('point_valid') and start.get('covariance_valid'):
        return start
    original = dict(start)
    current = dict(start)
    continuation = []
    started = time.perf_counter()
    try:
        K, p = np.asarray(start['alpha']).shape
        mapping = _Parameterisation(K, p, 'unrestricted', 0)
        for _ in range(MAX_CONTINUATIONS):
            pi, alpha = np.asarray(current['pi']), np.asarray(current['alpha'])
            reference = float(current['log_likelihood'])
            def objective(z):
                prob, shape, J = mapping.decode(z)
                ev = evaluate(X, prob, shape, with_information=False)
                return -(ev.log_likelihood-reference)/len(X), -(J.T @ ev.score)/len(X)
            fitted = minimize(objective, mapping.encode(pi, alpha), jac=True,
                              method='L-BFGS-B', bounds=mapping.bounds,
                              options={'maxiter': 1000, 'ftol': 1e-15, 'gtol': 1e-11,
                                       'maxls': 50, 'maxcor': 30})
            pi, alpha, _ = mapping.decode(fitted.x)
            pi, alpha, trajectory = polish(X, pi, alpha)
            ev, diagnostic = core.point_diagnostics(X, pi, alpha)
            candidate = {'pi': pi, 'alpha': alpha, 'log_likelihood': ev.log_likelihood,
                         **diagnostic, 'optimizer_success': bool(fitted.success),
                         'message': str(fitted.message), 'iterations': int(fitted.nit),
                         'polishing': trajectory}
            candidate['accepted'] = bool(ev.log_likelihood >=
                reference-core.HIGHER_FAILED_LL_TOLERANCE)
            continuation.append(candidate)
            if not candidate['accepted']:
                break
            current.update(candidate)
            if diagnostic['boundary_hit'] or (diagnostic['point_valid'] and diagnostic['covariance_valid']):
                break
    except TimeoutError as exc:
        current.update(point_valid=False, covariance_valid=False, method_deadline_hit=True,
                       error=str(exc))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        continuation.append({'error': f'{type(exc).__name__}: {exc}', 'accepted': False})
    current['initial_stage'] = original
    current['continuations'] = continuation
    current['continuation_seconds'] = time.perf_counter()-started
    current['seconds'] = original.get('seconds', 0.) + current['continuation_seconds']
    return current


def fit_dmm(X, K, partitions):
    baseline = core.fit_dmm(X, K, partitions)
    # A timed-out search must not receive an unbounded second chance.
    if any(start.get('method_deadline_hit') for start in baseline['starts']):
        return {**baseline, 'continuation_protocol': 'bounded-interior-v1',
                'original_stage': baseline.copy()}
    starts = []
    for index, start in enumerate(baseline['starts']):
        updated = continue_start(X, start)
        starts.append(updated)
        if updated.get('method_deadline_hit'):
            starts.extend(baseline['starts'][index+1:])
            break
    candidates = [s for s in starts if s.get('log_likelihood') is not None]
    if not candidates:
        return {**baseline, 'starts': starts, 'original_stage': baseline.copy()}
    selected = max(candidates, key=lambda s: (s.get('point_valid', False), s['log_likelihood']))
    _, diagnostic = core.point_diagnostics(X, selected['pi'], selected['alpha'])
    result = core._mixture_result(X, selected['pi'], selected['alpha'], diagnostic, starts, 'dmm')
    result['original_stage'] = baseline
    result['continuation_protocol'] = 'bounded-interior-v1'
    return result
