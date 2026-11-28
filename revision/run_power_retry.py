"""One bounded, same-data retry of the original three-part power study.

Explore every unrestricted-fit assignment of the restricted component, then
polish feasible interior candidates with unchanged diagnostics. Historical
records are immutable inputs; this run writes an explicit replacement overlay.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import time

import numpy as np

from .archive_impact import historical_sample
from .campaign_worker import (combine_full_fits, estimate_record,
                              _guard_against_higher_em)
from .fitting import ReferenceFit, align_full_to_null, fit_reference
from .hypotheses import linear_constraint
from .likelihood import evaluate
from .power_polish import polish_reference
from .power_initials import symmetric_q_initial
from .records import REPOSITORY, create_run, write_json
from .run_calibration import HIGHER_LIKELIHOOD_TOLERANCE, _evaluate_tests, _fit_record
from .run_campaign import digest, exclusive_record, live_json, utc


def restore_fit(X, stored, hypothesis, component):
    """Re-evaluate stored parameters, retaining original candidate diagnostics."""
    pi, alpha = np.asarray(stored['pi']), np.asarray(stored['alpha'])
    ev = evaluate(X, pi, alpha)
    if abs(ev.log_likelihood - stored['log_likelihood']) > 1e-6:
        raise ValueError('Stored likelihood does not reproduce on the regenerated data')
    return ReferenceFit(pi, alpha, ev.log_likelihood, ev.score, ev.information,
        ev.responsibilities, stored['success'], stored['gradient_norm'],
        stored['constraint_residual'], stored['n_iter'], stored['start_records'],
        hypothesis, component, stored['transformed_gradient_norm'],
        stored['boundary_hit'], stored['message'], stored['diagnostic_reason'],
        tuple(stored['label_permutation']))


def assignment_initials(full, component):
    """Cover each fitted cluster without consulting generating parameters."""
    for source in range(len(full.pi)):
        order = np.arange(len(full.pi))
        order[component], order[source] = order[source], order[component]
        yield source, order, (full.pi[order], full.alpha[order])


def polish_pool(X, candidates, hypothesis, component, errors):
    """Polish all failed interior candidates that could alter selection."""
    best_success = max((fit.log_likelihood for _, fit in candidates if fit.success), default=-np.inf)
    starts = [(stage, r) for stage, fit in candidates for r in fit.start_records
              if not r['success'] and not r['boundary_hit']
              and r['diagnostic_reason'] == 'tangent_score_exceeds_tolerance'
              and r['log_likelihood'] > best_success + HIGHER_LIKELIHOOD_TOLERANCE]
    seen = set()
    for stage, row in starts:
        p = row['parameters']
        key = json.dumps(p, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        try:
            refined = polish_reference(X, len(p['pi']), initial=(p['pi'],p['alpha']),
                hypothesis=hypothesis, component=component)
            candidates.append((f'{stage}:polished_start_{row["start"]}',refined))
        except Exception as exc:
            errors.append({'stage':'polish','error':f'{type(exc).__name__}: {exc}'})
    return combine_full_fits(candidates)


def retry_record(record):
    """Return new record; preserve original tests and same-data SHA256."""
    start = time.perf_counter()
    task = record['task']
    if task['K'] != 3 or task['p'] != 3 or task['n'] != 3000:
        raise ValueError('This attempt is restricted to original K=3, p=3, n=3000 test datasets')
    if task['hypothesis'] not in ('T1','T3','T4'):
        raise ValueError('No retry of the diagnostic near-empty-component T2 score design')
    X = historical_sample(task['n'], np.asarray(task['pi']), np.asarray(task['alpha']), task['data_seed'])
    data_hash = hashlib.sha256(X.astype('<f8').tobytes(order='C')).hexdigest()
    if data_hash != record['data_sha256']:
        raise ValueError('Regenerated data do not match original campaign hash')
    h, comp = task['hypothesis'], task['component']
    errors = []
    full = restore_fit(X, record['full'], 'unrestricted', comp)
    null = restore_fit(X, record['null'], h, comp)
    full_candidates = [('stage3_full',full)]
    full, full_stage = polish_pool(X, full_candidates, 'unrestricted', comp, errors)
    null_candidates = [('stage3_null',null)]
    assignment_records = []
    if h in ('T3','T4'):
        for source, order, initial in assignment_initials(full,comp):
            label = f'full_cluster_{source}_restricted'
            try:
                fit = fit_reference(X,3,hypothesis=h,component=comp,initial=initial,
                    n_starts=1,seed=task['fit_seed'],max_iter=1000,gradient_tolerance=1e-5)
                null_candidates.append((label,fit))
                assignment_records.append({'restricted_source_cluster':source,
                    'permutation':order.tolist(),'log_likelihood':fit.log_likelihood,
                    'success':fit.success})
            except Exception as exc:
                errors.append({'stage':label,'error':f'{type(exc).__name__}: {exc}'})
            if h == 'T3':
                label = f'full_cluster_{source}_symmetric_Q_start'
                try:
                    pi0, alpha0, q_info = symmetric_q_initial(X,full.pi,full.alpha,
                        source_component=source,component=comp)
                    fit = fit_reference(X,3,hypothesis=h,component=comp,initial=(pi0,alpha0),
                        n_starts=1,seed=task['fit_seed'],max_iter=1000,gradient_tolerance=1e-5)
                    null_candidates.append((label,fit))
                    assignment_records.append({'restricted_source_cluster':source,
                        'permutation':order.tolist(),'initialiser':'weighted_symmetric_Q',
                        'Q_diagnostics':q_info,'log_likelihood':fit.log_likelihood,
                        'success':fit.success})
                except Exception as exc:
                    errors.append({'stage':label,'error':f'{type(exc).__name__}: {exc}'})
    null, null_stage = polish_pool(X,null_candidates,h,comp,errors)
    # Only a superior feasible null requires a new full-model warm start.
    if null.log_likelihood > full.log_likelihood + HIGHER_LIKELIHOOD_TOLERANCE:
        try:
            warm = fit_reference(X,3,initial=(null.pi,null.alpha),n_starts=1,
                seed=task['fit_seed'],max_iter=1000,gradient_tolerance=1e-5)
            full_candidates.append(('new_null_warm_start',warm))
            full, full_stage = polish_pool(X,full_candidates,'unrestricted',comp,errors)
        except Exception as exc:
            errors.append({'stage':'full_null_warm_start','error':f'{type(exc).__name__}: {exc}'})
    full = align_full_to_null(X,full,null)
    full, em_guard = _guard_against_higher_em(full,record.get('legacy_fit',{}))
    tests = _evaluate_tests(null,full,linear_constraint(3,3,h,comp),h)
    for result in tests.values():
        result['diagnostic_only'] = bool(record.get('diagnostic_only',False))
    result = {**record,'null':{**_fit_record(null),'selected_search':null_stage},
        'full':{**_fit_record(full),'selected_search':full_stage,
                'historical_em_comparison_guard':em_guard},
        'tests':tests,'estimates':estimate_record(full,np.asarray(task['pi']),np.asarray(task['alpha'])),
        'retry':{'method':'all_fitted_component_assignments_with_symmetric_Q_starts_then_raw_nullspace_polish',
            'source_tests':record['tests'],'source_null_log_likelihood':record['null']['log_likelihood'],
            'source_full_log_likelihood':record['full']['log_likelihood'],
            'null_log_likelihood_change':null.log_likelihood-record['null']['log_likelihood'],
            'full_log_likelihood_change':full.log_likelihood-record['full']['log_likelihood'],
            'assignment_records':assignment_records,'errors':errors,
            'data_hash_verified':True,'elapsed_seconds':time.perf_counter()-start}}
    # Old estimate diagnostics remain explicitly attributed to the source run.
    if 'legacy_comparison' in result:
        result['retry']['source_legacy_comparison'] = result.pop('legacy_comparison')
    return result


def select_records(records, profile):
    selected = [r for r in records if r['task']['kind'] in ('curve','size','power')
                and (r['task']['hypothesis'] in ('T3','T4')
                     or (r['task']['hypothesis']=='T1' and any(not t['valid'] for t in r['tests'].values())))]
    if profile == 'pilot':
        chosen = {}
        for r in selected:
            t = r['task']
            key = (t['hypothesis'],t['kind'],t.get('effect'))
            if t['kind']=='curve' or any(not test['valid'] for test in r['tests'].values()):
                chosen.setdefault((key,'first'),r)
                if any(not test['valid'] for test in r['tests'].values()):
                    chosen.setdefault((key,'first_invalid'),r)
        selected = list({r['task']['id']:r for r in chosen.values()}.values())
    return sorted(selected,key=lambda r:r['task']['id'])


def prepare(campaign,profile,workers,run_id=None):
    campaign = Path(campaign).resolve()
    paths = sorted((campaign/'replicates').glob('*.json'))
    records = [json.loads(p.read_text()) for p in paths]
    selected = select_records(records,profile)
    output = create_run('power-retry',run_id)
    source = output/'source'
    for folder in ('revision','sim_dmm'):
        for path in sorted((REPOSITORY/folder).rglob('*.py')):
            dest = source/path.relative_to(REPOSITORY)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dest)
    config = {'campaign':str(campaign),'profile':profile,'workers':workers,
        'ids':[r['task']['id'] for r in selected],
        'method':'All K fitted-component assignments for T3/T4; additional weighted symmetric-Q starts for T3; then exact raw-nullspace Newton polishing.',
        'selection_rule':'All original T3/T4 size, fixed-power and curve datasets; invalid original T1 cases. Pilot takes first and first invalid by cell.',
        'scope':'Same data hashes; K=3 p=3 N=3000; no new DGP, no tolerance changes, no truth-based starts.',
        'settings':{'n_starts_per_assignment':1,'additional_T3_Q_starts_per_assignment':1,
                    'max_iter':1000,'gradient_tolerance':1e-5,'max_polish_steps':30},
        'boundary_policy':'Keep boundary/indefinite failures invalid. No boundary-LRT variant used in primary retry.'}
    write_json(output/'configuration.json',config)
    write_json(output/'input_manifest.json',{'sha256':{p.name:digest(p) for p in paths},
        'campaign_frozen_manifest_sha256':digest(campaign/'frozen_manifest.json')})
    frozen=[output/'configuration.json',output/'input_manifest.json',*source.rglob('*.py')]
    write_json(output/'frozen_manifest.json',{'sha256':{str(p.relative_to(output)):digest(p) for p in frozen}})
    (output/'replicates').mkdir()
    command=['systemd-run','--user',f'--unit=dmm-{output.name}','--collect','--service-type=exec',
        f'--working-directory={source}','--property=Nice=5','--property=MemoryMax=8G','--property=CPUQuota=400%',
        f'--property=StandardOutput=append:{output / "worker.log"}','--property=StandardError=inherit',
        '--setenv=OPENBLAS_NUM_THREADS=1','--setenv=OMP_NUM_THREADS=1','--setenv=PYTHONDONTWRITEBYTECODE=1',
        f'--setenv=PYTHONPATH={source}',f'--setenv=MPLCONFIGDIR={output / "mpl-cache"}',
        sys.executable,'-B','-m','revision.run_power_retry','run','--directory',str(output)]
    with (output/'launch_service.sh').open('x') as f:
        f.write('#!/bin/sh\nset -eu\nexec '+shlex.join(command)+'\n')
    write_json(output/'status.json',{'status':'prepared','total':len(selected),'completed':0,'created_utc':utc()})
    print(output,flush=True)
    return output


def run_one(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Original input hash changed: {path}')
    record=json.loads(Path(path).read_text())
    result=retry_record(record)
    result['retry']['source_record_sha256']=expected
    return result


def run(output):
    output=Path(output).resolve()
    for name,expected in json.loads((output/'frozen_manifest.json').read_text())['sha256'].items():
        if digest(output/name)!=expected:
            raise ValueError(f'Frozen retry source/input changed: {name}')
    config=json.loads((output/'configuration.json').read_text())
    source=Path(config['campaign'])
    hashes=json.loads((output/'input_manifest.json').read_text())['sha256']
    completed={p.stem for p in (output/'replicates').glob('*.json')}
    start=time.perf_counter()
    status={'status':'running','total':len(config['ids']),'completed':len(completed),
        'started_utc':utc(),'pid':os.getpid(),'retry_errors':0}
    live_json(output/'status.json',status)
    with ProcessPoolExecutor(max_workers=config['workers']) as executor:
        pending={executor.submit(run_one,source/'replicates'/f'{identifier}.json',hashes[f'{identifier}.json']):identifier
            for identifier in config['ids'] if identifier not in completed}
        for future in as_completed(pending):
            identifier=pending[future]
            try:
                result=future.result()
            except Exception as exc:
                # Retain source tests with an explicit unsuccessful retry, never silently drop a dataset.
                result=json.loads((source/'replicates'/f'{identifier}.json').read_text())
                result['retry']={'error':f'{type(exc).__name__}: {exc}','source_record_sha256':hashes[f'{identifier}.json']}
                status['retry_errors']+=1
            exclusive_record(output/'replicates'/f'{identifier}.json',result)
            status['completed']+=1
            status.update({'updated_utc':utc(),'elapsed_seconds':time.perf_counter()-start})
            live_json(output/'status.json',status)
            if status['completed']%25==0 or status['completed']==status['total']:
                print(f"{status['completed']}/{status['total']} retries saved",flush=True)
    # Verify every original record before combining the immutable original run and this overlay.
    def merged():
        for name,expected in sorted(hashes.items()):
            original=source/'replicates'/name
            if digest(original)!=expected:
                raise ValueError(f'Original input hash changed: {name}')
            replacement=output/'replicates'/name
            yield json.loads((replacement if replacement.exists() else original).read_text())
    from .campaign_summary import export_campaign
    reports=output/'reports'
    reports.mkdir(exist_ok=False)
    export_campaign(merged(),reports,source/'inputs')
    status.update({'status':'completed','updated_utc':utc(),'elapsed_seconds':time.perf_counter()-start})
    live_json(output/'status.json',status)
    print(f'Completed: {output}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--campaign',required=True)
    prep.add_argument('--profile',choices=('pilot','full'),required=True)
    prep.add_argument('--workers',type=int,choices=range(1,5),default=4)
    prep.add_argument('--run-id')
    execute=sub.add_parser('run');execute.add_argument('--directory',required=True)
    args=parser.parse_args()
    if args.command=='prepare':prepare(args.campaign,args.profile,args.workers,args.run_id)
    else:run(args.directory)


if __name__=='__main__':
    main()
