#!/usr/bin/env python3
"""Small deterministic numerical checks; no model fitting or production run."""
import hashlib
import importlib
import json
import os
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import numpy as np
from numpy.testing import assert_allclose
from revision.em_bridge import historical_source_metadata
from revision.likelihood import evaluate
from revision.highdim_information import StructuredInformation
from revision.precision_bias_correction import dirichlet_precision_bias_constant
from revision.campaign_design import make_tasks
from revision.consistency_extension import make_tasks as small_n_tasks, summarise_attempts
from revision.moderate_benchmark_design import make_tasks as moderate_tasks
from revision.precision_validation_production_worker import plan_specifications
for name in ('revision.campaign_worker','revision.run_power_retry','revision.moderate_benchmark_runner',
             'revision.highdim_global_validation_worker','revision.realdata_selection',
             'revision.realdata_comparators','revision.realdata_inference'):
    importlib.import_module(name)
manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
for row in manifest['files']:
    assert hashlib.sha256((ROOT/row['path']).read_bytes()).hexdigest()==row['release_sha256'],row['path']
historical_source_metadata()
assert len(make_tasks(profile='full',include_null_centred=False))==8000
extension=small_n_tasks()
design=json.loads((ROOT/'configs/consistency_small_n_design.json').read_text())
assert len(extension)==200
assert [sum(t['n']==n for t in extension) for n in (100,200)]==[100,100]
assert hashlib.sha256(json.dumps(extension,sort_keys=True,separators=(',',':')).encode()).hexdigest()==design['task_sha256_canonical_json']
# Unavailable fits must remain in the attempted denominators for both methods.
unavailable=[{'task':t,'error':'deliberate synthetic unavailable-fit check'} for t in extension]
failed=summarise_attempts(unavailable,unavailable)
assert failed['datasets']==200 and failed['valid_point_estimates']==0
for cell in failed['cells']:
    assert cell['attempted']==100
    for method in cell['methods'].values():
        assert len(method['parameters'])==24
        assert all(p['attempted']==100 and p['estimate_valid']==0 and p['se_valid']==0 for p in method['parameters'])
assert len(moderate_tasks('production'))==200
specs=plan_specifications();assert len(specs)==400
assert {s['p'] for s in specs}=={10000,15000}
# Metadata only above: no high-dimensional arrays or data generation.
pi=np.array([.5,.5]);alpha=np.array([[15.,3.,4.],[3.,15.,4.]])
rng=np.random.default_rng(716)
X=np.vstack([rng.dirichlet(a,100) for a in alpha])
dense=evaluate(X,pi,alpha)
structured=StructuredInformation(X,pi,alpha)
rhs=np.arange(len(dense.score),dtype=float)+1
assert_allclose(structured.solve(rhs),np.linalg.solve(dense.information,rhs),rtol=2e-8,atol=2e-8)
a=np.array([2.3,4.2,6.1]);result=dirichlet_precision_bias_constant(a)
numeric=[]
for j in range(len(a)):
    e=np.eye(len(a))[j]*1e-4
    numeric.append((dirichlet_precision_bias_constant(a+e)['bias_constant']-dirichlet_precision_bias_constant(a-e)['bias_constant'])/2e-4)
assert_allclose(result['gradient'],numeric,rtol=2e-6,atol=2e-6)
print('PASS: source hashes, imports, frozen designs, structured information and bias-gradient checks.')
print('PASS: frozen N100/N200 tasks and unavailable-fit denominator checks.')
print('Largest generated matrix: 200 observations by 3 parts. No fitting or production execution.')
