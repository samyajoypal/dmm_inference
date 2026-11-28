"""Fresh production study for the frozen separated-component precision correction.

The four technical pilots are excluded. Every cell has 100 independent datasets;
no restricted fits or global tests run. Local validation permits p=3,5,20 only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import scipy

from .highdim_fitting import fit
from .highdim_production_worker import _check_allocation, _save_data, clustering_diagnostics
from .highdim_worker import (
    _atomic, _fit_record, deadline, estimation_targets, generate,
    well_separated_parameters,
)
from .precision_validation_worker import CELLS, corrected_precision_targets


SEED_MASTER = 20261126
SEED_NAMESPACE = 48291
REPETITIONS = 100
MAX_SECONDS = 14100


def task_specification(index, *, validation_p=None):
    if (isinstance(index, (bool, np.bool_))
            or not isinstance(index, (int, np.integer))
            or not 0 <= index < REPETITIONS * len(CELLS)):
        raise ValueError('Production index must be an integer in 0..399')
    if validation_p is not None and validation_p not in (3, 5, 20):
        raise ValueError('Local validation permits only p=3,5,20')
    index = int(index)
    cell, replicate = divmod(index, REPETITIONS)
    p, pair = CELLS[cell]
    seeds = np.random.SeedSequence(
        [SEED_MASTER, SEED_NAMESPACE, index, int(validation_p or 0)]
    ).generate_state(2)
    return {
        'task_index': index, 'cell': cell, 'replicate': replicate,
        'N': 500 if validation_p is None else 240,
        'p': p if validation_p is None else int(validation_p),
        'production_p': p, 'K': 2, 'shape_pair': pair,
        'data_seed': int(seeds[0]), 'fit_seed': int(seeds[1]),
        'seed_master': SEED_MASTER, 'seed_namespace': SEED_NAMESPACE,
        'pilot_only': False, 'production': True,
        'validation_only': validation_p is not None,
    }


def plan_specifications():
    """Return the full manifest without generating or fitting any dataset."""
    return [task_specification(index) for index in range(REPETITIONS * len(CELLS))]


def run_task(index, output_root, *, max_seconds=MAX_SECONDS, validation_p=None):
    spec = task_specification(index, validation_p=validation_p)
    if not np.isfinite(max_seconds) or not 1 <= max_seconds <= MAX_SECONDS:
        raise ValueError('Application deadline must be in 1..14100 seconds')
    if validation_p is None:
        _check_allocation(index)
    output = Path(output_root) / f'task-{index:03d}'
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    sources = [
        'precision_validation_production_worker.py', 'precision_validation_worker.py',
        'precision_bias_correction.py', 'highdim_fitting.py', 'highdim_information.py',
        'highdim_worker.py', 'highdim_production_worker.py', '__init__.py',
    ]
    record = {
        **spec, 'status': 'running',
        'started_UTC': datetime.now(timezone.utc).isoformat(),
        'source_sha256': {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in sources
        },
        'environment': {
            'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__,
            'SLURM_JOB_ID': os.environ.get('SLURM_JOB_ID'),
            'SLURM_ARRAY_TASK_ID': os.environ.get('SLURM_ARRAY_TASK_ID'),
        },
        'settings': {
            'starts_full': 4, 'restricted_fit': False, 'global_tests': False,
            'application_deadline_seconds': max_seconds, 'gradient_tolerance': 1e-5,
        },
        'primary_target': 'Corrected scalar precision marginal raw95interval, weight-inclusive delta SE',
        'scope': 'Separated-component marginal inference; 100 fresh datasets per cell; all technical pilots excluded.',
    }
    _atomic(output / 'design.json', record, exclusive=True)

    def progress(stage):
        _atomic(output / 'progress.json', {
            'stage': stage, 'elapsed_seconds': time.perf_counter() - started,
        })

    try:
        with deadline(max_seconds):
            pi, alpha, v = well_separated_parameters(spec['p'], *spec['shape_pair'])
            X, labels = generate(spec['N'], pi, alpha, spec['data_seed'])
            _save_data(output, X, labels, pi, alpha)
            record['data_sha256'] = hashlib.sha256(X.astype('<f8').tobytes(order='C')).hexdigest()
            record['generating_pi'], record['generating_alpha'] = pi, alpha
            progress('unrestricted_fit')
            full = fit(
                X, seed=spec['fit_seed'], n_starts=4,
                on_start=lambda i, s: progress(f'unrestricted:start-{i}:seed-{s}'),
                on_finish=lambda r: _atomic(
                    output / f"unrestricted-start-{r['start_index']:02d}.json", r, exclusive=True,
                ),
            )
            record['full'] = _fit_record(full)
            _atomic(output / 'full.json', record['full'], exclusive=True)
            if full.success:
                record['clustering'] = clustering_diagnostics(full.information.gamma, labels)
                record['ordinary_estimation'] = estimation_targets(full, pi, alpha, v)
                progress('precision_correction')
                try:
                    record['corrected_precision'] = corrected_precision_targets(
                        full, spec['N'], record['ordinary_estimation'],
                    )
                except TimeoutError:
                    raise
                except Exception as exc:
                    record['corrected_precision'] = {
                        'valid': False, 'reason': f'{type(exc).__name__}: {exc}',
                    }
            else:
                record['ordinary_estimation'] = {'valid': False, 'reason': full.reason}
                record['corrected_precision'] = {'valid': False, 'reason': 'invalid_full_fit'}
            record['status'] = 'completed'
    except Exception as exc:
        record.update(
            status='timed_out' if isinstance(exc, TimeoutError) else 'failed',
            error=f'{type(exc).__name__}: {exc}',
        )
    record.update(
        elapsed_seconds=time.perf_counter() - started,
        peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.,
        finished_UTC=datetime.now(timezone.utc).isoformat(),
    )
    _atomic(output / 'result.json', record, exclusive=True)
    progress(record['status'])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-index', type=int, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=MAX_SECONDS)
    parser.add_argument('--validation-p', type=int, choices=(3, 5, 20))
    args = parser.parse_args()
    result = run_task(
        args.task_index, args.output_dir,
        max_seconds=args.max_seconds, validation_p=args.validation_p,
    )
    print(json.dumps({
        k: result[k] for k in ('task_index', 'status', 'elapsed_seconds', 'peak_RSS_MiB')
    }))
    return int(result['status'] != 'completed')


if __name__ == '__main__':
    raise SystemExit(main())
