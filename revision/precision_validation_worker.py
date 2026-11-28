"""Four fresh precision-correction pilot tasks; pending separate HPC approval.

No global tests or restricted fitting. Local execution permits p=3,5,20 only.
Pilot observations are excluded from any subsequent production study.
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
from scipy.stats import norm

from .highdim_fitting import fit
from .highdim_production_worker import _check_allocation, _save_data, clustering_diagnostics
from .highdim_worker import _atomic, _fit_record, deadline, estimation_targets, generate, well_separated_parameters
from .precision_bias_correction import separated_precision_correction


SEED_NAMESPACE = 47291
MAX_SECONDS = 1740
CELLS = ((10000,(2.,4.)),(10000,(2.,6.)),(15000,(2.,4.)),(15000,(2.,6.)))


def task_specification(index, *, validation_p=None):
    if isinstance(index,(bool,np.bool_)) or not isinstance(index,(int,np.integer)) or not 0<=index<4:
        raise ValueError('Pilot index must be an integer in0..3')
    if validation_p is not None and validation_p not in (3,5,20):
        raise ValueError('Local validation permits only p=3,5,20')
    index=int(index); p,pair=CELLS[index]
    seeds=np.random.SeedSequence([20261126,SEED_NAMESPACE,index,int(validation_p or 0)]).generate_state(2)
    return {'task_index':index,'cell':index,'replicate':0,'N':500 if validation_p is None else 240,
            'p':p if validation_p is None else int(validation_p),'production_p':p,'K':2,
            'shape_pair':pair,'data_seed':int(seeds[0]),'fit_seed':int(seeds[1]),
            'seed_namespace':SEED_NAMESPACE,'pilot_only':True,'production':False,
            'validation_only':validation_p is not None,'excluded_from_future_production':True}


def corrected_precision_targets(model, n, ordinary):
    """Apply the frozen scalar correction only at numerically hard assignments."""
    gamma=np.asarray(model.information.gamma)
    maximum=gamma.max(axis=1)
    if not np.all(maximum==1.):
        return {'valid':False,'reason':'not_numerically_separated',
                'minimum_max_posterior':float(maximum.min()),
                'scope':'The current correction has not been extended to overlap.'}
    result=separated_precision_correction(model.pi,model.alpha,n)
    masses=gamma.sum(axis=0)
    if not np.allclose(result['fitted_masses'],masses,rtol=0,atol=1e-7):
        return {'valid':False,'reason':'fitted_weight_mass_disagrees_with_responsibility_mass'}
    # Estimation uses only fitted quantities. Truth alignment follows afterwards.
    z=float(norm.ppf(.975)); rows=[]
    for component,slot in enumerate(ordinary['truth_alignment'],start=1):
        target=next(r for r in ordinary['targets'] if r['parameter']==f'tau_{component}')
        old_se=float(target['Louis_SE']); recalculated=float(result['ordinary_SE'][slot])
        if not np.isclose(old_se,recalculated,rtol=1e-10,atol=1e-10):
            return {'valid':False,'reason':'separated_information_does_not_reproduce_ordinary_precision_SE'}
        estimate=float(result['estimate'][slot]); truth=float(target['truth'])
        row={'parameter':f'tau_{component}','fitted_slot':int(slot),'truth':truth,
             'ordinary_estimate':float(result['original_estimate'][slot]),'estimate':estimate,
             'ordinary_Louis_SE':old_se,'separated_information_SE':recalculated,
             'ordinary_SE_relative_difference':recalculated/old_se-1.,
             'plugin_correction':float(result['correction'][slot]),
             'fitted_mass':float(result['fitted_masses'][slot]),'variants':{}}
        for name,se in (('conditional_delta',result['conditional_SE'][slot]),
                        ('weight_inclusive_delta',result['delta_SE'][slot]),
                        ('original_SE_recenter_diagnostic',old_se)):
            lower,upper=estimate-z*se,estimate+z*se
            log_interval=np.exp(np.log(estimate)+np.array([-1.,1.])*z*se/estimate)
            row['variants'][name]={'SE':float(se),'raw_interval':[float(lower),float(upper)],
                'raw_covered':bool(lower<=truth<=upper),'log_interval':log_interval,
                'log_covered':bool(log_interval[0]<=truth<=log_interval[1])}
        rows.append(row)
    return {'valid':True,'targets':rows,'primary_interval':'weight_inclusive_delta_raw',
            'delta_covariance_fitted_order':result['delta_covariance'],
            'minimum_max_posterior':float(maximum.min()),
            'mean_max_posterior':float(maximum.mean()),
            'maximum_posterior_product':float(np.max(gamma[:,0]*gamma[:,1])),
            'separation_guard':'Every fitted maximum posterior equals1 in recorded floating-point arithmetic; fixed before pilot.',
            'estimator_inputs':['fitted alpha','fitted pi','N'],
            'scope':'Marginal precision correction under separated-component information; pilot alone cannot establish coverage.'}


def run_task(index, output_root, *, max_seconds=MAX_SECONDS, validation_p=None):
    spec=task_specification(index,validation_p=validation_p)
    if not np.isfinite(max_seconds) or not 1<=max_seconds<=MAX_SECONDS:
        raise ValueError('Application deadline must be in1..1740 seconds')
    if validation_p is None: _check_allocation(index)
    output=Path(output_root)/f'task-{index:03d}'
    output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    sources=['precision_validation_worker.py','precision_bias_correction.py','highdim_fitting.py',
             'highdim_information.py','highdim_worker.py','highdim_production_worker.py']
    record={**spec,'status':'running','started_UTC':datetime.now(timezone.utc).isoformat(),
            'source_sha256':{name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in sources},
            'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,
                'SLURM_JOB_ID':os.environ.get('SLURM_JOB_ID'),'SLURM_ARRAY_TASK_ID':os.environ.get('SLURM_ARRAY_TASK_ID')},
            'settings':{'starts_full':4,'restricted_fit':False,'global_tests':False,
                        'application_deadline_seconds':max_seconds,'gradient_tolerance':1e-5},
            'primary_target':'Corrected scalar precision marginal raw95interval, weight-inclusive delta SE',
            'scope':'Four engineering/validation pilot datasets, excluded from production; no coverage claim from four observations.'}
    _atomic(output/'design.json',record,exclusive=True)
    def progress(stage):
        _atomic(output/'progress.json',{'stage':stage,'elapsed_seconds':time.perf_counter()-started})
    try:
        with deadline(max_seconds):
            pi,alpha,v=well_separated_parameters(spec['p'],*spec['shape_pair'])
            X,labels=generate(spec['N'],pi,alpha,spec['data_seed'])
            _save_data(output,X,labels,pi,alpha)
            record['data_sha256']=hashlib.sha256(X.astype('<f8').tobytes(order='C')).hexdigest()
            record['generating_pi'],record['generating_alpha']=pi,alpha
            progress('unrestricted_fit')
            full=fit(X,seed=spec['fit_seed'],n_starts=4,
                     on_start=lambda i,s:progress(f'unrestricted:start-{i}:seed-{s}'),
                     on_finish=lambda r:_atomic(output/f"unrestricted-start-{r['start_index']:02d}.json",r,exclusive=True))
            record['full']=_fit_record(full)
            _atomic(output/'full.json',record['full'],exclusive=True)
            if full.success:
                record['clustering']=clustering_diagnostics(full.information.gamma,labels)
                record['ordinary_estimation']=estimation_targets(full,pi,alpha,v)
                progress('precision_correction')
                try:
                    record['corrected_precision']=corrected_precision_targets(full,spec['N'],record['ordinary_estimation'])
                except TimeoutError: raise
                except Exception as exc:
                    record['corrected_precision']={'valid':False,'reason':f'{type(exc).__name__}: {exc}'}
            else:
                record['ordinary_estimation']={'valid':False,'reason':full.reason}
                record['corrected_precision']={'valid':False,'reason':'invalid_full_fit'}
            record['status']='completed'
    except Exception as exc:
        record.update(status='timed_out' if isinstance(exc,TimeoutError) else 'failed',error=f'{type(exc).__name__}: {exc}')
    record.update(elapsed_seconds=time.perf_counter()-started,
                  peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
                  finished_UTC=datetime.now(timezone.utc).isoformat())
    _atomic(output/'result.json',record,exclusive=True);progress(record['status'])
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-index',type=int,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--max-seconds',type=float,default=MAX_SECONDS)
    parser.add_argument('--validation-p',type=int,choices=(3,5,20))
    args=parser.parse_args()
    result=run_task(args.task_index,args.output_dir,max_seconds=args.max_seconds,validation_p=args.validation_p)
    print(json.dumps({k:result[k] for k in ('task_index','status','elapsed_seconds','peak_RSS_MiB')}))
    return int(result['status']!='completed')


if __name__=='__main__': raise SystemExit(main())
