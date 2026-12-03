#!/usr/bin/env python3
"""Portable entry points; numerical engines and frozen designs are unchanged."""
from __future__ import annotations
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
# Set before importing NumPy or a numerical library.
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
os.environ['PYTHONPATH'] = str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')
import numpy as np
from revision.records import write_json
from revision.benchmark_runner import _safe_value


def save(path, value):
    write_json(Path(path), _safe_value(value))


def new_output(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def original(args):
    from revision.campaign_design import make_tasks, SETTINGS
    from revision.campaign_worker import execute_task
    from revision.campaign_summary import summarise_campaign
    from revision.highdim_worker import deadline
    from revision.run_power_retry import retry_record
    tasks = make_tasks(profile='full', include_null_centred=False)
    if args.reported_only:
        tasks = [t for t in tasks if t['kind'] in ('estimation', 'consistency', 'size') or t['hypothesis'] == 'T4']
    if args.limit:
        tasks = tasks[:args.limit]
    output = new_output(args.output); (output/'replicates').mkdir()
    save(output/'tasks.json', tasks)
    save(output/'settings.json', {'settings': SETTINGS, 'reported_only': args.reported_only,
                                  'T4_assignment_search': True, 'limit': args.limit})
    records=[]
    for task in tasks:
        try:
            with deadline(SETTINGS['task_timeout_seconds']):
                record=execute_task(task, SETTINGS)
            if task['hypothesis']=='T4' and 'full' in record and 'null' in record:
                save(output/'replicates'/(task['id']+'-initial.json'), record)
                try:
                    with deadline(300): record=retry_record(record)
                except Exception as exc:
                    record['assignment_search_error']=f'{type(exc).__name__}: {exc}'
        except Exception as exc:
            record={'task': task, 'error': f'{type(exc).__name__}: {exc}'}
        save(output/'replicates'/(task['id']+'.json'), record); records.append(record)
        print(task['id'], record.get('error','completed'), flush=True)
    save(output/'summary.json', summarise_campaign(records))


def consistency_small_n(args):
    from revision.campaign_design import SETTINGS
    from revision.campaign_worker import execute_task
    from revision.consistency_extension import make_tasks, summarise_attempts
    from revision.highdim_worker import deadline
    from revision.opg_supplement import replay_record, write_summary_csv
    tasks = make_tasks()
    if args.limit:
        tasks = tasks[:args.limit]
    output = new_output(args.output)
    (output/'replicates').mkdir(); (output/'paired_information').mkdir()
    save(output/'tasks.json', tasks)
    save(output/'configuration.json', {
        'sample_sizes': [100, 200], 'replicates_per_sample_size': 100,
        'planned_production_datasets': 200, 'selected_tasks': len(tasks),
        'settings': SETTINGS, 'limit': args.limit,
        'execution_check_only': args.limit is not None,
        'data_seed_namespace': [20261203, 910, 2],
        'fit_seed_namespace': [20261203, 911, 2],
        'excluded_engineering_pilots': 4,
        'failure_policy': 'Retain every attempted dataset; no replacement or retries',
        'source_manifest_sha256': hashlib.sha256((ROOT/'SOURCE_MANIFEST.json').read_bytes()).hexdigest(),
    })
    records, pairs = [], []
    for task in tasks:
        try:
            with deadline(SETTINGS['task_timeout_seconds']):
                record = execute_task(task, SETTINGS)
        except Exception as exc:
            record = {'task': task, 'error': f'{type(exc).__name__}: {exc}'}
        path = output/'replicates'/(task['id']+'.json')
        save(path, record)
        # Replay the serialised record, exactly as for saved study estimates.
        record = json.loads(path.read_text())
        try:
            pair = replay_record(record)
        except Exception as exc:
            pair = {'task': task, 'error': f'{type(exc).__name__}: {exc}',
                    'paired': False}
        pair['source_record_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        save(output/'paired_information'/path.name, pair)
        records.append(record); pairs.append(pair)
        print(task['id'], record.get('error', pair.get('error', 'completed')), flush=True)
    summary = summarise_attempts(records, pairs)
    summary.update({'planned_production_datasets': 200,
                    'execution_check_only': args.limit is not None,
                    'excluded_engineering_pilots': 4})
    save(output/'summary.json', summary)
    write_summary_csv(output/'summary.csv', summary)


def moderate(args):
    from revision.moderate_benchmark_design import make_tasks
    from revision.moderate_benchmark_runner import execute
    from revision.moderate_benchmark_assessment import assess_saved
    import revision.benchmark_legacy as legacy
    tasks=make_tasks('production')
    if args.limit: tasks=tasks[:args.limit]
    vendor=ROOT/'vendor/legacy'
    if not args.without_native:
        verify_native(vendor)
    else:
        legacy.LEGACY_METHODS=()
    config=json.loads((ROOT/'configs/moderate_settings.json').read_text())
    config.update(r_library=str(Path(args.r_library).resolve()), python_legacy=str(vendor))
    if not (Path(config['r_library'])/'Compositional/DESCRIPTION').is_file():
        raise ValueError('Install Compositional 8.5 into --r-library first')
    config['native_comparisons_included']=not args.without_native
    output=new_output(args.output);(output/'work').mkdir();(output/'replicates').mkdir()
    save(output/'configuration.json',config);save(output/'tasks.json',tasks)
    records=[]
    for task in tasks:
        try: record=execute(task,config,output)
        except Exception as exc:record={'task':task,'error':f'{type(exc).__name__}: {exc}'}
        save(output/'replicates'/(task['id']+'.json'),record);records.append(record)
        print(task['id'],record.get('error','completed'),flush=True)
    save(output/'assessment.json',assess_saved(records,tasks))


def verify_native(path):
    expected=json.loads((ROOT/'configs/native_sources.json').read_text())
    for name,receipt in expected.items():
        file=path/name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=receipt['sha256']:
            raise ValueError('Missing or different frozen comparator source: '+name)


def import_native(args):
    source=Path(args.source).resolve();verify_native(source)
    target=ROOT/'vendor/legacy'
    if target.exists():raise FileExistsError('Refusing to replace existing comparator source tree')
    for name in json.loads((ROOT/'configs/native_sources.json').read_text()):
        dst=target/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/name,dst)
    verify_native(target)
    print('Frozen comparator sources imported without changes.')


def highdim_prepare(args):
    from revision.precision_validation_production_worker import plan_specifications
    output=new_output(args.output);(output/'results').mkdir()
    shutil.copytree(ROOT/'revision',output/'source/revision',ignore=shutil.ignore_patterns('__pycache__'))
    save(output/'tasks.json',plan_specifications())
    print('Prepared 400 task specifications. No data generated and no model fitted.')


def require_compute():
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Real-data computation requires a Slurm compute allocation')


def realdata_prepare(args):
    from revision.realdata_runner import preprocess_csv, DATASETS
    output=new_output(args.output)
    for spec in DATASETS:
        name=spec['name']; X,labels,genes,receipt=preprocess_csv(Path(args.data)/f'tcga_{name}_filtered.csv')
        if receipt['raw_sha256']!=spec['raw_sha256'] or X.shape!=(spec['N'],spec['p']):
            raise ValueError('Dataset fingerprint or preprocessed dimensions differ: '+name)
        d=output/name;d.mkdir()
        for key,value in [('X',X),('labels',labels),('genes',genes)]:np.save(d/(key+'.npy'),value,allow_pickle=False)
        receipt['source']=f'tcga_{name}_filtered.csv'
        save(d/'preprocessing.json',receipt)
    print('Prepared fixed matrices. No model fitted.')


def realdata(args):
    require_compute()
    from revision.realdata_selection import run_selection
    from revision.realdata_comparators import run_comparison
    from revision.realdata_fitting import fit
    from revision.realdata_information import RealDataInformation
    from revision.realdata_inference import scalar_targets,tests_for_constraint
    X=np.load(Path(args.inputs)/args.dataset/'X.npy',allow_pickle=False)
    index=0 if args.dataset=='luad' else 1
    output=new_output(args.output)
    if args.operation=='selection':
        K=args.K;task=index*6+K-1
        seed=int(np.random.SeedSequence([20261126,92000,task]).generate_state(1)[0])
        initial=None
        if K==2:
            model=ROOT/'data/starting_values'/args.dataset
            genes=np.load(Path(args.inputs)/args.dataset/'genes.npy',allow_pickle=False)
            if not np.array_equal(genes,np.load(model/'genes.npy',allow_pickle=False)):
                raise ValueError('Gene order differs from archived starting values')
            initial=tuple(np.load(model/(n+'.npy'),allow_pickle=False) for n in ('saved_pi','saved_alpha'))
        record=run_selection(X,K,seed=seed,initial=initial)
    elif args.operation=='comparison':
        from revision.realdata_comparators import METHODS
        task=12+index*len(METHODS)+METHODS.index(args.method)
        seed=int(np.random.SeedSequence([20261126,92000,task]).generate_state(1)[0])
        if args.method in ('gdmm','ndmm','vdmm','hard_dmm'):verify_native(ROOT/'vendor/legacy')
        record=run_comparison(X,{'method':args.method,'K':2,'n_starts':2,'seed':seed,
                              'r_library':str(Path(args.r_library).resolve()),'vendor':str(ROOT/'vendor/legacy')},output)
    else:
        if args.fit is None:raise ValueError('--fit must point to the saved K=2 selection result')
        row=json.loads(Path(args.fit).read_text());pi=np.asarray(row['pi']);alpha=np.asarray(row['alpha'])
        if row['K']!=2 or not row['native_fit_success'] or not row.get('point_valid'):
            raise ValueError('Need a numerically accepted, finite-interior K=2 fit')
        expected_hash=hashlib.sha256(np.asarray(X,dtype='<f8').tobytes(order='C')).hexdigest()
        if row.get('X_sha256')!=expected_hash:raise ValueError('Selected fit belongs to different input data')
        info=RealDataInformation(X,pi,alpha)
        if np.sqrt(info.quadratic_score()) > 1e-5:
            raise ValueError('Saved unrestricted fit fails the score tolerance')
        full=SimpleNamespace(pi=pi,alpha=alpha,success=True,constraint=None,
            log_likelihood=row['log_likelihood'],gradient_norm=row['gradient_norm'],information=info)
        record={'dataset':args.dataset,'K':2,'conditional_on_selected_fit':True,
                'targets':scalar_targets(info),'tests':{},'precision_bias_correction':False}
        for ci,constraint in enumerate(('equal_weights','equal_precision')):
            seed=int(np.random.SeedSequence([20261126,96000,index,ci]).generate_state(1)[0])
            null=fit(X,2,seed=seed,n_starts=6,initial=(pi,alpha),constraint=constraint)
            record['tests'][constraint]=tests_for_constraint(X,full,null,constraint)
            save(output/(constraint+'.json'),{'pi':null.pi,'alpha':null.alpha,'success':null.success,
                  'reason':null.reason,'gradient_norm':null.gradient_norm,'log_likelihood':null.log_likelihood})
    record['X_sha256']=hashlib.sha256(np.asarray(X,dtype='<f8').tobytes(order='C')).hexdigest()
    save(output/'result.json',record)
    print('Saved',output/'result.json')


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('original');s.add_argument('--output',required=True);s.add_argument('--limit',type=int);s.add_argument('--reported-only',action='store_true');s.set_defaults(run=original)
    s=sub.add_parser('consistency-small-n',help='Scenario 1 at N=100 and 200, with Louis and OPG intervals');s.add_argument('--output',required=True);s.add_argument('--limit',type=int);s.set_defaults(run=consistency_small_n)
    s=sub.add_parser('moderate');s.add_argument('--output',required=True);s.add_argument('--limit',type=int);s.add_argument('--r-library',required=True);s.add_argument('--without-native',action='store_true');s.set_defaults(run=moderate)
    s=sub.add_parser('import-native');s.add_argument('--source',required=True);s.set_defaults(run=import_native)
    s=sub.add_parser('highdim-prepare');s.add_argument('--output',required=True);s.set_defaults(run=highdim_prepare)
    s=sub.add_parser('realdata-prepare');s.add_argument('--data',required=True);s.add_argument('--output',required=True);s.set_defaults(run=realdata_prepare)
    s=sub.add_parser('realdata');s.add_argument('operation',choices=['selection','comparison','inference']);s.add_argument('--dataset',choices=['luad','coad'],required=True);s.add_argument('--inputs',required=True);s.add_argument('--output',required=True);s.add_argument('--K',type=int,choices=range(1,7),default=2);s.add_argument('--method',choices=['compositional','gmm_alr_diag','gmm_ilr_diag','kmeans_alr','kmeans_ilr','gdmm','ndmm','vdmm','hard_dmm'],default='compositional');s.add_argument('--r-library',default='Rlibrary');s.add_argument('--fit');s.set_defaults(run=realdata)
    args=p.parse_args()
    if hasattr(args,'limit') and args.limit is not None and args.limit<1:p.error('--limit must be positive')
    args.run(args)

if __name__=='__main__':main()
