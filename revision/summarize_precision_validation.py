"""Read-only summaries of the fresh, frozen precision-validation studies.

Pilot summaries are technical diagnostics. Only production datasets contribute
production Monte Carlo summaries; unavailable intervals are never zero coverage.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import numpy as np

CELLS = ((10000, (2., 4.)), (10000, (2., 6.)),
         (15000, (2., 4.)), (15000, (2., 6.)))
Z95 = 1.959963984540054
VARIANTS = ('weight_inclusive_delta', 'conditional_delta', 'original_SE_recenter_diagnostic')


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and bool(np.isfinite(value))


def interval_valid(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(finite(v) for v in value) and value[0] <= value[1])


def mean(values):
    return float(np.mean(values)) if len(values) else None


def sd(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def wilson(successes, n):
    if not n:
        return [None, None]
    p = successes/n
    denominator = 1 + Z95**2/n
    centre = (p + Z95**2/(2*n))/denominator
    half = Z95*np.sqrt(p*(1-p)/n + Z95**2/(4*n*n))/denominator
    return [float(max(0., centre-half)), float(min(1., centre+half))]


def expected_targets(cell):
    p, (low, high) = CELLS[cell]
    tau = p*(low+high)/2
    result = {'pi_1': .5}
    for k in range(2):
        for j in sorted(set((0, p//2-1, p//2, p-1))):
            a = high if (j < p//2) == (k == 0) else low
            result[f'alpha_{k+1}_{j+1}'] = a
            result[f'mu_{k+1}_{j+1}'] = a/tau
        result[f'tau_{k+1}'] = tau
        result[f'balanced_mean_contrast_{k+1}'] = ((1 if k == 0 else -1)
                                                   * np.sqrt(p)*(high-low)/(high+low))
    return result


def _validate_spec(record, index, pilot):
    cell, replicate = (index, 0) if pilot else divmod(index, 100)
    p, pair = CELLS[cell]
    namespace = 47291 if pilot else 48291
    seeds = np.random.SeedSequence([20261126, namespace, index, 0]).generate_state(2)
    expected = {'task_index': index, 'cell': cell, 'replicate': replicate,
                'N': 500, 'K': 2, 'p': p, 'production_p': p,
                'pilot_only': pilot, 'production': not pilot, 'validation_only': False,
                'seed_namespace': namespace, 'data_seed': int(seeds[0]), 'fit_seed': int(seeds[1])}
    if any(record.get(k) != v or type(record.get(k)) is not type(v) for k, v in expected.items()):
        raise ValueError(f'Task {index}: wrong design, seeds or pilot/production stage')
    if tuple(record.get('shape_pair', ())) != pair:
        raise ValueError(f'Task {index}: wrong generating shape pair')
    if pilot and record.get('excluded_from_future_production') is not True:
        raise ValueError('Pilot must be excluded from production')


def _fallback_targets(record, cell):
    """Retain point estimates if uncertainty calculations failed afterwards."""
    full = record.get('full', {})
    if full.get('success') is not True or 'pi' not in full or 'alpha' not in full:
        return {}
    p, (low, high) = CELLS[cell]
    pi, alpha = np.asarray(full['pi'], float), np.asarray(full['alpha'], float)
    if (pi.shape != (2,) or alpha.shape != (2, p) or not np.all(np.isfinite(alpha))
            or not np.all(np.isfinite(pi)) or np.any(alpha <= 0) or np.any(pi <= 0)
            or not np.isclose(pi.sum(), 1., rtol=0, atol=1e-10)):
        raise ValueError('Successful full fit has invalid fitted parameters')
    truth = np.empty_like(alpha)
    truth[0, :p//2], truth[0, p//2:] = high, low
    truth[1] = truth[0, ::-1]
    cost = np.mean((np.log(truth)[:, None] - np.log(alpha)[None])**2, axis=2)
    cost += (.5-pi[None])**2
    order = (0, 1) if cost[0, 0]+cost[1, 1] <= cost[0, 1]+cost[1, 0] else (1, 0)
    points = {'pi_1': float(pi[order[0]])}
    for k, slot in enumerate(order):
        a = alpha[slot]; tau = float(a.sum()); mu = a/tau
        points[f'tau_{k+1}'] = tau
        points[f'balanced_mean_contrast_{k+1}'] = float(np.sqrt(p)*(mu[:p//2].sum()-mu[p//2:].sum()))
        for j in sorted(set((0, p//2-1, p//2, p-1))):
            points[f'alpha_{k+1}_{j+1}'] = float(a[j])
            points[f'mu_{k+1}_{j+1}'] = float(mu[j])
    return points


def load_records(results, expected_tasks=400, pilot=False):
    if type(expected_tasks) is not int or not 1 <= expected_tasks <= (4 if pilot else 400):
        raise ValueError('Expected tasks must lie within the frozen design')
    root = Path(results).resolve()
    if (root/'results').is_dir():
        root = root/'results'
    if not root.is_dir():
        raise ValueError('Results directory does not exist')
    records, started, hashes, fingerprints = {}, set(), {}, None
    for directory in sorted(root.glob('task-*')):
        if not directory.is_dir():
            continue
        match = re.fullmatch(r'task-(\d{3})', directory.name)
        if not match or int(match[1]) >= expected_tasks:
            raise ValueError(f'Unexpected task directory: {directory}')
        index = int(match[1])
        for name in ('design.json', 'result.json'):
            path = directory/name
            if not path.exists():
                continue
            raw = path.read_bytes(); record = json.loads(raw)
            _validate_spec(record, index, pilot)
            sources = record.get('source_sha256')
            if not isinstance(sources, dict) or not sources or any(
                    not isinstance(v, str) or not re.fullmatch('[a-f0-9]{64}', v) for v in sources.values()):
                raise ValueError(f'Task {index}: missing or malformed source fingerprint')
            if fingerprints is None:
                fingerprints = sources
            elif fingerprints != sources:
                raise ValueError('Mixed source fingerprints within the study')
            hashes[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
            started.add(index)
            if name == 'result.json':
                if record.get('status') not in ('completed', 'failed', 'timed_out'):
                    raise ValueError('A final result must have a terminal worker status')
                # Large fitted arrays/start histories are retained in raw files,
                # not duplicated 400 times in the summary's working memory.
                compact = {k: record.get(k) for k in ('task_index', 'cell', 'status', 'error',
                           'elapsed_seconds', 'peak_RSS_MiB', 'ordinary_estimation',
                           'corrected_precision', 'clustering')}
                compact['fallback_points'] = _fallback_targets(record, record['cell'])
                compact['full'] = {k: record.get('full', {}).get(k) for k in ('success', 'reason')}
                records[index] = compact
    return root, records, started, hashes, fingerprints


def _rows(targets, expected):
    rows = {}
    for row in targets:
        name = row.get('parameter')
        if name not in expected or name in rows:
            raise ValueError('Unknown or duplicate target')
        if not finite(row.get('truth')) or not np.isclose(row['truth'], expected[name], rtol=1e-12, atol=1e-12):
            raise ValueError('Recorded truth differs from the frozen design')
        rows[name] = row
    return rows


def summarize_target(observations, truth, planned):
    """Each observation contains independent dataset-level point/SE/intervals."""
    truth = float(truth)
    estimates = [r['estimate'] for r in observations if finite(r.get('estimate'))]
    errors = [value-truth for value in estimates]
    valid_se = [r for r in observations if finite(r.get('estimate'))
                and finite(r.get('SE')) and r['SE'] > 0]
    empirical_sd = sd(estimates)
    paired_sd = sd([r['estimate'] for r in valid_se])
    mean_se = mean([r['SE'] for r in valid_se])
    intervals = [r for r in valid_se if interval_valid(r.get('interval'))]
    covered = sum(bool(r['interval'][0] <= truth <= r['interval'][1]) for r in intervals)
    # Stored flags must agree with the actual limits; do not silently repair them.
    for row in intervals:
        actual = row['interval'][0] <= truth <= row['interval'][1]
        if row.get('covered') is not None and (type(row['covered']) is not bool or row['covered'] != actual):
            raise ValueError('Stored coverage flag disagrees with interval endpoints')
    n = len(intervals); coverage = covered/n if n else None
    return {'truth': float(truth), 'planned': planned, 'point_valid': len(estimates),
            'point_unavailable': planned-len(estimates), 'bias': mean(errors),
            'relative_bias': mean(errors)/truth if errors and truth else None,
            'RMSE': float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            'empirical_SD': empirical_sd,
            'bias_MCSE': float(empirical_sd/np.sqrt(len(estimates))) if empirical_sd is not None else None,
            'SE_valid': len(valid_se), 'mean_SE': mean_se,
            'empirical_SD_on_SE_available': paired_sd,
            'SE_to_empirical_SD': mean_se/paired_sd if paired_sd is not None and paired_sd > 0 else None,
            'interval_valid': n, 'interval_unavailable': planned-n, 'covered': covered,
            'coverage_given_available': coverage,
            'coverage_MCSE': float(np.sqrt(coverage*(1-coverage)/n)) if n else None,
            'coverage_Wilson95': wilson(covered, n),
            'mean_interval_width': mean([r['interval'][1]-r['interval'][0] for r in intervals]),
            'coverage_planned_identification_bounds': [covered/planned, (covered+planned-n)/planned] if planned else [None, None]}


def summarize(results, *, expected_tasks=400, pilot=False):
    root, records, started, hashes, fingerprints = load_records(results, expected_tasks, pilot)
    cells = []
    for cell, (p, pair) in enumerate(CELLS):
        indices = [i for i in range(expected_tasks) if (i if pilot else i//100) == cell]
        group = [records[i] for i in indices if i in records]
        expected = expected_targets(cell)
        ordinary = {name: [] for name in expected}
        corrected = {name: {variant: [] for variant in VARIANTS} for name in ('tau_1', 'tau_2')}
        full_valid = corrected_valid = 0
        failures, correction_failures = Counter(), Counter()
        for record in group:
            valid = record['full'].get('success') is True
            correction = record.get('corrected_precision') or {}
            if not valid:
                failures[record['full'].get('reason') or record.get('error') or 'missing_full_fit'] += 1
            else:
                full_valid += 1
            rows = _rows((record.get('ordinary_estimation') or {}).get('targets', []), expected)
            for name, truth in expected.items():
                row = rows.get(name, {})
                if valid:
                    ordinary[name].append({'estimate': row.get('estimate', record['fallback_points'].get(name)),
                                           'SE': row.get('Louis_SE'), 'interval': row.get('raw_interval'),
                                           'covered': row.get('raw_covered')})
            if valid and correction.get('valid') is True:
                corrected_valid += 1
                corrected_rows = _rows(correction.get('targets', []), {n: expected[n] for n in corrected})
                if set(corrected_rows) != set(corrected):
                    raise ValueError('Valid correction must contain both component precisions')
                for name, row in corrected_rows.items():
                    for variant in VARIANTS:
                        interval = row.get('variants', {}).get(variant, {})
                        corrected[name][variant].append({'estimate': row.get('estimate'), 'SE': interval.get('SE'),
                                                       'interval': interval.get('raw_interval'),
                                                       'covered': interval.get('raw_covered')})
            else:
                correction_failures[correction.get('reason') or 'correction_not_available'] += 1
        planned = len(indices)
        cells.append({'cell': cell, 'p': p, 'shape_pair': pair,
                      'counts': {'planned': planned, 'attempted_with_worker_record': len(set(indices)&started),
                                 'final_records': len(group), 'completed': sum(r['status']=='completed' for r in group),
                                 'full_fit_valid': full_valid, 'correction_valid': corrected_valid,
                                 'no_final_record': planned-len(group)},
                      'statuses': dict(Counter(r['status'] for r in group)),
                      'full_fit_failure_reasons': dict(failures), 'correction_unavailable_reasons': dict(correction_failures),
                      'ordinary': {name: summarize_target(rows, expected[name], planned) for name, rows in ordinary.items()},
                      'corrected_precision': {name: {variant: summarize_target(rows, expected[name], planned)
                          for variant, rows in variants.items()} for name, variants in corrected.items()},
                      'runtime_seconds': {'mean': mean([r['elapsed_seconds'] for r in group if finite(r.get('elapsed_seconds'))]),
                                          'maximum': max([r['elapsed_seconds'] for r in group if finite(r.get('elapsed_seconds'))], default=None)},
                      'maximum_RSS_MiB': max([r['peak_RSS_MiB'] for r in group if finite(r.get('peak_RSS_MiB'))], default=None)})
    return {'created_UTC': datetime.now(timezone.utc).isoformat(), 'results': str(root),
            'stage': 'pilot' if pilot else 'production', 'expected_tasks': expected_tasks,
            'primary_interval': 'weight_inclusive_delta_raw',
            'interpretation': ('Technical pilot diagnostics only; four datasets cannot establish coverage.' if pilot else
                'Fresh production validation of marginal inference under numerically separated components; no global-test or overlapping-mixture claim.'),
            'denominator_note': 'Coverage conditions on available intervals. Missing intervals are unavailable, not observed noncoverage. Planned-denominator bounds show missing-result uncertainty; Wilson intervals quantify Monte Carlo uncertainty only among available intervals. Attempted counts require worker records, not scheduler-only attempts.',
            'source_sha256': fingerprints, 'input_sha256': hashes, 'cells': cells}


def readable(summary):
    lines = ['PRECISION VALIDATION — '+summary['stage'].upper(), summary['interpretation'], summary['denominator_note'], '']
    for cell in summary['cells']:
        lines.extend([f"Cell {cell['cell']}: p={cell['p']}, alpha blocks={cell['shape_pair']}",
                      'Counts: '+json.dumps(cell['counts'], sort_keys=True)])
        for name in ('tau_1', 'tau_2'):
            for method, row in [('ordinary', cell['ordinary'][name]),
                                ('corrected primary', cell['corrected_precision'][name]['weight_inclusive_delta'])]:
                def fmt(value):
                    return 'N/A' if value is None else f'{value:.6g}'
                lines.append(f"  {name} {method}: bias={fmt(row['bias'])}; RMSE={fmt(row['RMSE'])}; empirical SD={fmt(row['empirical_SD'])}; mean SE={fmt(row['mean_SE'])}; SE/SD={fmt(row['SE_to_empirical_SD'])}; coverage={row['covered']}/{row['interval_valid']} ({fmt(row['coverage_given_available'])}); Wilson95={row['coverage_Wilson95']}; mean width={fmt(row['mean_interval_width'])}")
        lines.append('')
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--expected-tasks', type=int, default=None)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    expected = args.expected_tasks if args.expected_tasks is not None else (4 if args.pilot else 400)
    summary = summarize(args.results, expected_tasks=expected, pilot=args.pilot)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    (args.output_dir/'summary.txt').write_text(readable(summary))
    print(readable(summary))


if __name__ == '__main__':
    main()
