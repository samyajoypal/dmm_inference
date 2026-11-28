"""Separate conservative finite-interior-solution selection diagnostic.

The archived benchmark's strict protocol is unchanged. This proposed protocol
can disregard a higher failed start only when direct evaluation diagnoses an
upper-shape-bound component concentrated on one observation. All selected-point
checks, all candidate K values, and all attempted starts remain mandatory.
This is not a claim of a global MLE or BIC/ICL consistency.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

import numpy as np

from .benchmark_core import HIGHER_FAILED_LL_TOLERANCE, point_diagnostics, select_grid
from .benchmark_design import reconstruct, sample_hash
from .fitting import _Parameterisation
from .likelihood import evaluate
from .records import REPOSITORY, create_run, write_json


POLICY_NAME = 'finite-interior-single-observation-exception-v1'
SINGLE_OBSERVATION_TOLERANCE = 1e-6
BOUNDARY_TOLERANCE = 1e-6  # Unchanged numerical-boundary tolerance.
RADIAL_SCORE_TOLERANCE = 1e-8
REPLAY_ABSOLUTE_TOLERANCE = 1e-7


def _finite(value):
    return value is not None and np.isfinite(value)


def _likelihood_matches(first, second):
    return bool(np.isclose(first, second, rtol=1e-12, atol=REPLAY_ABSOLUTE_TOLERANCE))


def diagnose_single_observation_escape(X, start):
    """Evaluate a saved point only. No fitting or threshold adaptation occurs."""
    report = {'eligible': False, 'components': []}
    try:
        pi, alpha = np.asarray(start['pi'], float), np.asarray(start['alpha'], float)
        K, p = alpha.shape
        mapping = _Parameterisation(K, p, 'unrestricted', 0)
        z = mapping.encode(pi, alpha)
        lo, hi = np.asarray(mapping.bounds).T
        lower_hits = z <= lo+BOUNDARY_TOLERANCE
        upper_hits = z >= hi-BOUNDARY_TOLERANCE
        report['lower_bound_coordinates'] = np.flatnonzero(lower_hits).tolist()
        report['upper_bound_coordinates'] = np.flatnonzero(upper_hits).tolist()
        if lower_hits.any() or upper_hits[:K-1].any():
            report['reason'] = 'other_boundary_type'
            return report
        shape_hits = upper_hits[K-1:].reshape(K, p)
        components = np.flatnonzero(shape_hits.any(axis=1))
        if not len(components):
            report['reason'] = 'no_upper_shape_boundary'
            return report
        ev = evaluate(X, pi, alpha, with_information=False)
        if not _finite(start.get('log_likelihood')) or not _likelihood_matches(ev.log_likelihood, start['log_likelihood']):
            report['reason'] = 'saved_likelihood_replay_mismatch'
            return report
        raw_score = ev.score[K-1:].reshape(K, p)
        for k in components:
            gamma = ev.responsibilities[:, k]
            observation = int(np.argmax(gamma))
            maximum = float(gamma[observation])
            other_mass = float(gamma.sum()-maximum)
            effective_count = float(gamma.sum())
            radial_score = float(alpha[k] @ raw_score[k])
            eligible = bool(abs(effective_count-1.) <= SINGLE_OBSERVATION_TOLERANCE
                            and abs(maximum-1.) <= SINGLE_OBSERVATION_TOLERANCE
                            and other_mass <= SINGLE_OBSERVATION_TOLERANCE
                            and radial_score > RADIAL_SCORE_TOLERANCE)
            report['components'].append({'component': int(k), 'observation': observation,
                'effective_count': effective_count, 'largest_responsibility': maximum,
                'other_responsibility_mass': other_mass, 'radial_precision_score': radial_score,
                'precision': float(alpha[k].sum()), 'maximum_shape': float(alpha[k].max()),
                'mixing_weight': float(pi[k]), 'eligible': eligible})
        report['eligible'] = all(row['eligible'] for row in report['components'])
        report['reason'] = ('single_observation_upper_shape_concentration' if report['eligible']
                            else 'concentration_checks_not_satisfied')
        report['replayed_log_likelihood'] = ev.log_likelihood
    except (KeyError, TypeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        report['reason'] = 'diagnostic_exception'
        report['error'] = f'{type(exc).__name__}: {exc}'
    return report


def reassess_candidate(X, row):
    """Assess a new named policy, leaving the saved row and its estimates intact."""
    result = {'K': row['K'], 'strict_valid': bool(row.get('point_valid')),
              'finite_interior_policy_valid': False, 'policy': POLICY_NAME,
              'blocking_reasons': [], 'higher_failed_starts': [], 'start_count': len(row.get('starts', [])),
              'selected_parameters_unchanged': True}
    starts = row.get('starts', [])
    if len(starts) != 5 or row.get('incomplete_starts') or any(s.get('method_deadline_hit') for s in starts):
        result['blocking_reasons'].append('incomplete_start_search')
    if any(not _finite(s.get('log_likelihood')) for s in starts):
        result['blocking_reasons'].append('missing_or_nonfinite_start_likelihood')
    try:
        pi, alpha = np.asarray(row['pi']), np.asarray(row['alpha'])
        ev, selected_diagnostic = point_diagnostics(X, pi, alpha)
        result['selected_point_diagnostics'] = selected_diagnostic
        if not selected_diagnostic['point_valid'] or not row.get('diagnostics', {}).get('point_valid'):
            result['blocking_reasons'].append('selected_point_fails_existing_checks')
        if not _finite(row.get('log_likelihood')) or not _likelihood_matches(ev.log_likelihood, row['log_likelihood']):
            result['blocking_reasons'].append('selected_likelihood_replay_mismatch')
        # The existing highest valid finite solution is retained verbatim.
        if not any(s.get('point_valid') and np.array_equal(s.get('pi'), pi)
                   and np.array_equal(s.get('alpha'), alpha) for s in starts):
            result['blocking_reasons'].append('selected_parameters_not_a_saved_valid_start')
        for index, start in enumerate(starts):
            ll = start.get('log_likelihood')
            if not _finite(ll) or ll <= ev.log_likelihood+HIGHER_FAILED_LL_TOLERANCE:
                continue
            if start.get('point_valid'):
                result['blocking_reasons'].append('higher_valid_start_not_selected')
                continue
            diagnosis = diagnose_single_observation_escape(X, start)
            result['higher_failed_starts'].append({'index': index, 'seed': start.get('seed'),
                'log_likelihood': ll, 'likelihood_above_selected': ll-ev.log_likelihood, **diagnosis})
            if not diagnosis['eligible']:
                result['blocking_reasons'].append('higher_failed_start_unresolved')
        result['selected_log_likelihood'] = ev.log_likelihood
        result['selected_parameters_sha256'] = hashlib.sha256(
            pi.astype('<f8').tobytes()+alpha.astype('<f8').tobytes()).hexdigest()
        result['finite_interior_policy_valid'] = not result['blocking_reasons']
    except (KeyError, TypeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        result['blocking_reasons'].append(f'selected_diagnostic_exception: {type(exc).__name__}: {exc}')
    result['blocking_reasons'] = sorted(set(result['blocking_reasons']))
    return result


def _selection_counts(rows, truth, criterion):
    selected = select_grid(rows, range(1, 7), criterion)
    if not selected['complete_grid']:
        return 'unresolved', selected
    chosen = selected['selected']['K']
    return ('correct' if chosen == truth else 'under' if chosen < truth else 'over'), selected


def run_saved_diagnostic():
    if any(os.environ.get(key) != '1' for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')):
        raise ValueError('Set BLAS/OpenMP thread limits to one')
    ceiling = 2*1024**3
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        ceiling = min(ceiling, hard)
    resource.setrlimit(resource.RLIMIT_AS, (ceiling, ceiling))
    started = time.perf_counter()
    def expired(signum, frame):
        raise TimeoutError('20-minute saved-data diagnostic ceiling reached')
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 1200)
    run = REPOSITORY/'revision_runs/benchmark-reviewer-v2-production'
    report_path = run/'reports-20261125T235143Z-0ce533c0/report_provenance.json'
    report = json.loads(report_path.read_text())
    output = create_run('finite-interior-selection-diagnostic')
    print(output, flush=True)
    protocol = {'policy': POLICY_NAME, 'phase': 'posthoc development on all 600 archived datasets',
        'no_refitting': True, 'no_new_data': True, 'no_original_modifications': True,
        'selected_point_thresholds': 'unchanged benchmark_core.point_diagnostics',
        'exception': 'every upper-shape-bound component has effective count and largest responsibility within 1e-6 of one, other mass<=1e-6, positive radial score>1e-8; no other boundary type',
        'single_observation_tolerance': SINGLE_OBSERVATION_TOLERANCE,
        'boundary_tolerance': BOUNDARY_TOLERANCE, 'radial_score_tolerance': RADIAL_SCORE_TOLERANCE,
        'missing_or_nonfinite_start_likelihood': 'unresolved', 'timeouts_or_incomplete_five_starts': 'unresolved',
        'all_K_required': list(range(1, 7)), 'all_attempts_retained': True,
        'statistical_interpretation': 'BIC/ICL at a numerically validated finite interior local solution; no global-maximum or consistency guarantee',
        'independent_validation': 'required on fresh moderate-separation data; saved-data recovery is not publication validation',
        'primary_analogy': 'https://mclust-org.github.io/mclust-book/chapters/02_mixture.html',
        'source_report': str(report_path), 'source_report_sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(),
        'resources': {'workers': 1, 'address_space_GiB': 2, 'wall_seconds': 1200}}
    write_json(output/'protocol.json', protocol)
    for relative in ('revision/regular_local_selection.py', 'revision/benchmark_core.py',
                     'revision/benchmark_design.py', 'revision/fitting.py', 'revision/likelihood.py'):
        destination = output/'source'/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as handle:
            handle.write((REPOSITORY/relative).read_bytes())
    with (output/'method_notes.txt').open('x') as handle:
        handle.write('FINITE INTERIOR SOLUTIONS AND CONCENTRATION\n\n'
            'For an interior composition x and alpha=t*x, Stirling expansion gives\n'
            'f(x; t*x) ~ (t/(2*pi))^((p-1)/2) / sqrt(product(x_j)). Thus for p>1\n'
            'a positive-weight component concentrated at an observation can send a\n'
            'mixture likelihood upward without a finite global optimum, while the\n'
            'remaining component(s) keep positive density on other observations.\n'
            'This derivation motivates distinguishing a concentration path from a\n'
            'finite interior stationary solution. It is not a theorem that every\n'
            'numerical boundary hit is such a path. The implemented exception is\n'
            'therefore deliberately narrower: upper shape bound, effectively one\n'
            'observation, positive radial precision score, and no other boundary.\n\n'
            'The mclust authors use a finite interior local maximum convention in\n'
            'their mixture-estimation discussion; this is methodological context,\n'
            'not a Dirichlet-specific BIC consistency result:\n'
            'https://mclust-org.github.io/mclust-book/chapters/02_mixture.html\n\n'
            'This proposed protocol changes the treatment of failed multistart\n'
            'attempts. It is not a retrospective correction of a coding error.\n'
            'The original strict results remain primary archived evidence. Fresh\n'
            'independent validation is necessary. Point checks do not themselves\n'
            'certify covariance, post-selection intervals, or global optimality.\n')
    cells = defaultdict(lambda: {'attempted': 0, 'strict': defaultdict(Counter), 'finite_interior': defaultdict(Counter)})
    hashes, records, concentration = {}, [], Counter()
    candidate_counts = Counter()
    try:
        for index, path in enumerate(sorted((run/'replicates').glob('*.json'))):
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != report['replicate_sha256'][path.name]:
                raise ValueError(f'Archived record hash mismatch: {path}')
            hashes[path.name] = digest
            record = json.loads(raw)
            X, _ = reconstruct(record['task'])
            if sample_hash(X) != record['data_sha256']:
                raise ValueError(f'Reconstructed data hash mismatch: {path}')
            original = [r for r in record['candidates'] if r['method'] == 'dmm']
            if sorted(r['K'] for r in original) != list(range(1, 7)):
                raise ValueError(f'Incomplete stored DMM grid: {path}')
            proposed, diagnoses = [], []
            for row in original:
                diagnosis = reassess_candidate(X, row)
                diagnoses.append(diagnosis)
                candidate_counts['strict_valid'] += int(diagnosis['strict_valid'])
                candidate_counts['finite_interior_valid'] += int(diagnosis['finite_interior_policy_valid'])
                candidate_counts['changed_to_valid'] += int(not diagnosis['strict_valid'] and diagnosis['finite_interior_policy_valid'])
                candidate_counts['changed_to_invalid'] += int(diagnosis['strict_valid'] and not diagnosis['finite_interior_policy_valid'])
                for start in diagnosis['higher_failed_starts']:
                    concentration[start['reason']] += 1
                proposed.append({**row, 'point_valid': diagnosis['finite_interior_policy_valid']})
            cell = record['task']['cell']
            cells[cell]['attempted'] += 1
            selections = {}
            for criterion in ('bic', 'icl'):
                strict_label, strict_result = _selection_counts(original, record['task']['K'], criterion)
                proposed_label, proposed_result = _selection_counts(proposed, record['task']['K'], criterion)
                cells[cell]['strict'][criterion][strict_label] += 1
                cells[cell]['finite_interior'][criterion][proposed_label] += 1
                selections[criterion] = {'strict': strict_result, 'finite_interior': proposed_result}
            item = {'id': record['task']['id'], 'cell': cell, 'true_K': record['task']['K'],
                    'record_sha256': digest, 'data_sha256': record['data_sha256'],
                    'candidate_diagnostics': diagnoses, 'selection': selections}
            write_json(output/f'record-{index:05d}.json', item)
            records.append({'id': item['id'], 'cell': cell, 'record_sha256': digest, 'data_sha256': item['data_sha256']})
            if (index+1) % 100 == 0:
                print(f'Checked {index+1}/600 saved datasets', flush=True)
        if len(records) != 600:
            raise ValueError('Expected all 600 archived datasets')
        for name, expected in hashes.items():
            if hashlib.sha256((run/'replicates'/name).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Archived source changed during diagnostic: {name}')
        summary = {'status': 'completed', 'policy': POLICY_NAME, 'cells': dict(cells),
            'candidate_counts': dict(candidate_counts), 'higher_failed_start_diagnoses': dict(concentration),
            'datasets_verified': len(records), 'all_600_input_hashes_unchanged': True,
            'all_600_data_hashes_verified': True, 'selected_estimates_unchanged': True,
            'elapsed_seconds': time.perf_counter()-started,
            'peak_RSS_MiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
            'interpretation': 'Posthoc development diagnostic only; all strict results preserved. No global MLE or selection consistency claim.'}
        write_json(output/'summary.json', summary)
        write_json(output/'input_manifest.json', hashes)
        lines = ['CONSERVATIVE FINITE-INTERIOR SELECTION: SAVED-DATA DEVELOPMENT DIAGNOSTIC', '',
            'No fits/new data. Original strict protocol and all saved estimates remain unchanged.',
            'Cell | attempted | strict BIC/ICL correct, unresolved | proposed BIC/ICL correct, unresolved']
        for cell, values in sorted(cells.items()):
            strict, new = values['strict'], values['finite_interior']
            lines.append(f"{cell} | {values['attempted']} | "
                f"{strict['bic']['correct']}/{strict['icl']['correct']}, {strict['bic']['unresolved']} | "
                f"{new['bic']['correct']}/{new['icl']['correct']}, {new['bic']['unresolved']}")
        lines.extend(['', f'Candidate counts: {dict(candidate_counts)}',
            f'Higher failed start diagnoses: {dict(concentration)}',
            f"Elapsed {summary['elapsed_seconds']:.2f}s; peak RSS {summary['peak_RSS_MiB']:.1f}MiB.",
            '1e-6 concentration thresholds were fixed before this diagnostic; no rate-based retuning.',
            'Fresh independent validation is required before publication use.'])
        with (output/'summary.txt').open('x') as handle:
            handle.write('\n'.join(lines)+'\n')
        print('\n'.join(lines), flush=True)
        return output
    except BaseException as exc:
        write_json(output/'failure.json', {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
                                         'elapsed_seconds': time.perf_counter()-started})
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    run_saved_diagnostic()
