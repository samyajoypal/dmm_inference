"""Estimation, interval and density assessment of unchanged saved benchmark fits.

No optimizer is called. Legacy finite estimates are assessed without relabelling
them MLEs. Mixture KL uses independent common test draws and simplex densities.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import signal
import time
import resource

import numpy as np
from scipy.linalg import helmert, solve_triangular
from scipy.special import digamma, gammaln, logsumexp

from .archive_impact import alignment, parameter_vectors
from .benchmark_design import reconstruct
from .benchmark_inference import parameter_inference
from .records import REPOSITORY, create_run, write_json

DMM_METHODS = ('dmm', 'compositional', 'gdmm', 'ndmm', 'vdmm', 'hard_dmm')
DENSITY_METHODS = DMM_METHODS + ('gmm_alr', 'gmm_ilr')
TEST_NAMESPACE = 86119


def dirichlet_kl(alpha, beta):
    """Exact KL(Dir(alpha)||Dir(beta)); no clipping or Monte Carlo estimate."""
    a, b = np.asarray(alpha, float), np.asarray(beta, float)
    if a.shape != b.shape or a.ndim != 1 or np.any(a <= 0) or np.any(b <= 0):
        raise ValueError('Positive same-dimensional shape vectors required')
    return float(gammaln(b).sum()-gammaln(b.sum())-gammaln(a).sum()+gammaln(a.sum())
                 +(a-b)@(digamma(a)-digamma(a.sum())))


def dmm_log_density(logx, pi, alpha):
    pi, alpha = np.asarray(pi, float), np.asarray(alpha, float)
    normalizer = gammaln(alpha.sum(axis=1))-gammaln(alpha).sum(axis=1)
    return logsumexp(logx@(alpha-1).T+normalizer+np.log(pi), axis=1)


def simplex_gmm_log_density(logx, row, coordinate):
    """Density w.r.t. dx_1...dx_(p-1), including transformation Jacobian."""
    p = logx.shape[1]
    if coordinate == 'alr':
        y = logx[:, :-1]-logx[:, -1, None]
        log_jacobian = -logx.sum(axis=1)
    elif coordinate == 'ilr':
        y = logx@helmert(p, full=False).T
        log_jacobian = -logx.sum(axis=1)-.5*np.log(p)
    else:
        raise ValueError('Expected alr or ilr')
    terms = []
    for weight, mean, covariance in zip(row['weights'], row['means'], row['covariances']):
        chol = np.linalg.cholesky(np.asarray(covariance))
        z = solve_triangular(chol, (y-np.asarray(mean)).T, lower=True, check_finite=False)
        terms.append(np.log(weight)-.5*(p-1)*np.log(2*np.pi)-np.log(np.diag(chol)).sum()
                     -.5*np.einsum('ij,ij->j', z, z))
    return logsumexp(np.array(terms), axis=0)+log_jacobian


def sample_test(pi, alpha, cell, size):
    seed = int(np.random.SeedSequence([20261126, TEST_NAMESPACE, cell]).generate_state(1)[0])
    rng = np.random.default_rng(seed)
    labels = rng.choice(len(pi), size=size, p=pi)
    x = np.empty((size, alpha.shape[1]))
    for k in range(len(pi)):
        x[labels == k] = rng.dirichlet(alpha[k], size=int(np.sum(labels == k)))
    if np.any(x <= 0):
        raise ValueError('Test generator produced zero; no clipping allowed')
    return x, seed


def finite_dmm(row, K, p):
    try:
        pi, alpha = np.asarray(row['pi'], float), np.asarray(row['alpha'], float)
        return (pi.shape == (K,) and alpha.shape == (K, p) and np.isfinite(pi).all()
                and np.isfinite(alpha).all() and np.all(pi > 0) and np.all(alpha > 0)
                and np.isclose(pi.sum(), 1, atol=1e-10, rtol=0))
    except (KeyError, TypeError, ValueError):
        return False


def point_metrics(row, true_pi, true_alpha):
    pi, alpha = np.asarray(row['pi']), np.asarray(row['alpha'])
    order = alignment(alpha, true_alpha)
    names, kinds, truth = parameter_vectors(true_pi, true_alpha)
    _, _, estimate = parameter_vectors(pi[order], alpha[order])
    tau = alpha.sum(axis=1)
    mu = alpha/tau[:, None]
    true_tau = true_alpha.sum(axis=1)
    true_mu = true_alpha/true_tau[:, None]
    comp_kl = np.array([dirichlet_kl(a, b) for a, b in zip(true_alpha, alpha[order])])
    weight_kl = float(true_pi@np.log(true_pi/pi[order]))
    return {'names': names, 'kinds': kinds, 'truth': truth, 'estimate': estimate,
            'matching': order, 'weighted_component_KL': float(true_pi@comp_kl),
            'joint_labelled_KL': weight_kl+float(true_pi@comp_kl),
            'mixture_mean_squared_error': float(np.mean((pi@mu-true_pi@true_mu)**2))}


def mcse(x):
    a = np.asarray(x, float)
    return float(a.std(ddof=1)/np.sqrt(len(a))) if len(a) > 1 else None


def point_summary(items):
    first = items[0]
    values = np.array([r['estimate'] for r in items])
    truth = np.asarray(first['truth'])
    errors = values-truth
    parameter = []
    for j, (name, kind) in enumerate(zip(first['names'], first['kinds'])):
        parameter.append({'name': name, 'kind': kind, 'truth': float(truth[j]),
                          'mean': float(values[:, j].mean()), 'bias': float(errors[:, j].mean()),
                          'RMSE': float(np.sqrt(np.mean(errors[:, j]**2))),
                          'empirical_SD': float(values[:, j].std(ddof=1)),
                          'bias_MCSE': mcse(errors[:, j]), 'returned': len(items)})
    by_kind = {}
    for kind in ('pi', 'alpha', 'mu', 'tau'):
        take = np.array(first['kinds']) == kind
        e = errors[:, take]
        by_kind[kind] = {'pooled_parameter_RMSE': float(np.sqrt(np.mean(e**2))),
                        'pooled_relative_RMSE': float(np.sqrt(np.mean((e/truth[take])**2))),
                        'mean_absolute_parameter_bias': float(np.abs(e.mean(axis=0)).mean()),
                        'replicate_mean_squared_errors': np.mean(e**2, axis=1).tolist()}
    return {'parameter': parameter, 'by_kind': by_kind,
            'weighted_component_KL_mean': float(np.mean([r['weighted_component_KL'] for r in items])),
            'joint_labelled_KL_mean': float(np.mean([r['joint_labelled_KL'] for r in items])),
            'mixture_mean_RMSE': float(np.sqrt(np.mean([r['mixture_mean_squared_error'] for r in items])))}


def interval_summary(items, attempted):
    valid = [r for r in items if r.get('valid_inference')]
    failures = dict(Counter(r.get('error', 'No validated saved interval available')
                           for r in items if not r.get('valid_inference')))
    if not valid:
        return {'attempted': attempted, 'valid': 0, 'failure_reasons': failures, 'parameter': []}
    first = valid[0]
    parameters = []
    for j, (name, kind) in enumerate(zip(first['names'], first['kinds'])):
        truth = first['truth'][j]
        est = np.array([r['estimate'][j] for r in valid])
        se = np.array([r['se'][j] for r in valid])
        raw_cover = [r['raw_lower'][j] <= truth <= r['raw_upper'][j] for r in valid]
        transformed = [r for r in valid if r.get('valid_transformed_intervals')]
        trans_cover = [r['transformed_lower'][j] <= truth <= r['transformed_upper'][j] for r in transformed]
        z = 1.959963984540054
        phat = float(np.mean(raw_cover)); nvalid = len(valid)
        denominator = 1+z*z/nvalid
        centre = (phat+z*z/(2*nvalid))/denominator
        half = z*np.sqrt(phat*(1-phat)/nvalid+z*z/(4*nvalid*nvalid))/denominator
        parameters.append({'name': name, 'kind': kind, 'truth': truth, 'valid': len(valid),
            'mean_SE': float(se.mean()), 'empirical_SD_valid_subset': float(est.std(ddof=1)),
            'raw_coverage': float(np.mean(raw_cover)), 'raw_coverage_MCSE': mcse(raw_cover),
            'raw_coverage_95_MC_Wilson': [float(centre-half), float(centre+half)],
            'raw_mean_width': float(np.mean([r['raw_upper'][j]-r['raw_lower'][j] for r in valid])),
            'raw_all_attempt_coverage_lower': float(sum(raw_cover)/attempted),
            'raw_all_attempt_coverage_upper': float((sum(raw_cover)+attempted-len(valid))/attempted),
            'transformed_valid': len(transformed),
            'transformed_coverage': float(np.mean(trans_cover)) if trans_cover else None,
            'transformed_mean_width': float(np.mean([r['transformed_upper'][j]-r['transformed_lower'][j] for r in transformed])) if transformed else None})
    return {'attempted': attempted, 'valid': len(valid), 'failure_reasons': failures, 'parameter': parameters}


def run(test_size=20000, max_seconds=1200):
    if test_size != 20000 or not 1 <= max_seconds <= 1200:
        raise ValueError('Approved assessment uses 20,000 test points/cell and <=20 minutes')
    started = time.perf_counter()
    def expired(*_):
        raise TimeoutError('Saved-output assessment exceeded its local 20-minute ceiling')
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max_seconds)
    output = create_run('comparison-estimation-development')
    config = {'scope': 'Saved output analysis only; no fitted models or changed estimates.',
              'test_size_per_cell': test_size, 'test_seed_namespace': TEST_NAMESPACE,
              'test_seed_rule': 'SeedSequence([20261126,86119,cell])',
              'training_run': str(REPOSITORY/'revision_runs/benchmark-reviewer-v2-production'),
              'known_K_only': True, 'max_seconds': max_seconds,
              'common_test_sample': 'Independent of training; shared by all methods and replicates in each cell.',
              'KL_direction': 'KL(generating mixture || fitted mixture), natural-log units per observation.',
              'alignment': 'Hungarian Euclidean shape-vector distance, same rule as accepted inference.',
              'coverage': 'Saved DMM Louis/OPG; independently evaluated common Louis/OPG at unchanged Compositional estimates, only when validated as stationary.',
              'limitations': ['Finite outputs are not necessarily converged MLEs.',
                 'Native historical algorithms do not provide comparable saved confidence intervals.',
                 'Component KL is labelled and is not mixture-density KL.',
                 'Common test-point numerical uncertainty and between-training-dataset MCSE are reported separately.',
                 'KL numerical estimates may be negative; no clipping is applied.',
                 'Known-K coverage does not establish coverage after selecting K.']}
    write_json(output/'configuration.json', config)
    paths = sorted((REPOSITORY/'revision_runs/benchmark-reviewer-v2-production/replicates').glob('*.json'))
    if len(paths) != 600:
        raise ValueError('Expected all 600 saved benchmark records')
    manifest = {}
    points, intervals, status = defaultdict(list), defaultdict(list), defaultdict(list)
    densities, paired, test_aggregates, paired_aggregates = defaultdict(list), defaultdict(list), {}, {}
    test_metadata, cell_info = {}, {}
    cached_cell = None
    for index, path in enumerate(paths):
        raw = path.read_bytes()
        manifest[path.name] = hashlib.sha256(raw).hexdigest()
        record = json.loads(raw)
        task = record['task']; cell = task['cell']; K = task['K']; p = task['p']
        true_pi, true_alpha = np.asarray(task['pi']), np.asarray(task['alpha'])
        if cached_cell != cell:
            Xtest, seed = sample_test(true_pi, true_alpha, cell, test_size)
            logx = np.log(Xtest)
            truth_log_density = dmm_log_density(logx, true_pi, true_alpha)
            test_metadata[cell] = {'seed': seed, 'N_test': test_size,
                                  'sha256': hashlib.sha256(Xtest.astype('<f8').tobytes()).hexdigest()}
            cell_info[cell] = {k: task[k] for k in ('scenario', 'n', 'p', 'K', 'separation')}
            cached_cell = cell
        rows = {r['method']: r for r in record['candidates'] if r['K'] == K}
        rows.update({r['method']: r for r in record['legacy']})
        record_loss, record_point = {}, {}
        for method in DENSITY_METHODS:
            row = rows.get(method, {})
            flags = {'id': task['id'], 'finite_parameters': False,
                     'saved_point_valid': row.get('point_valid', False),
                     'likelihood_stationary': (row.get('diagnostics', row.get('likelihood_diagnostics', {}))).get('point_valid'),
                     'native_converged': row.get('native', {}).get('native_converged')}
            try:
                if method in DMM_METHODS:
                    if not finite_dmm(row, K, p):
                        raise ValueError('Finite positive DMM parameters unavailable')
                    result = point_metrics(row, true_pi, true_alpha)
                    result['id'] = task['id']
                    points[cell, method].append(result)
                    record_point[method] = result
                    fitted_density = dmm_log_density(logx, row['pi'], row['alpha'])
                else:
                    fitted_density = simplex_gmm_log_density(logx, row, method.split('_')[1])
                if not np.isfinite(fitted_density).all():
                    raise ValueError('Nonfinite predictive log density')
                flags['finite_parameters'] = True
                loss = truth_log_density-fitted_density
                record_loss[method] = loss
                densities[cell, method].append({'id': task['id'], 'KL': float(loss.mean()),
                    'test_integration_MCSE': mcse(loss)})
                test_aggregates.setdefault((cell, method), np.zeros(test_size))[:] += loss
            except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
                flags['error'] = str(exc)
            status[cell, method].append(flags)
        for method, loss in record_loss.items():
            if method == 'dmm' or 'dmm' not in record_loss:
                continue
            difference = record_loss['dmm']-loss
            pr = {'id': task['id'], 'DMM_minus_comparator_KL': float(difference.mean())}
            if method in record_point:
                for kind in ('pi', 'alpha', 'mu', 'tau'):
                    a, b = record_point['dmm'], record_point[method]
                    mask = np.array(a['kinds']) == kind
                    ea = np.asarray(a['estimate'])[mask]-np.asarray(a['truth'])[mask]
                    eb = np.asarray(b['estimate'])[mask]-np.asarray(b['truth'])[mask]
                    pr[f'DMM_minus_comparator_{kind}_MSE'] = float(np.mean(ea**2)-np.mean(eb**2))
            paired[cell, method].append(pr)
            paired_aggregates.setdefault((cell, method), np.zeros(test_size))[:] += difference
        # Use unchanged saved DMM inference. Compositional intervals are our
        # explicitly labelled evaluator, not output supplied by that package.
        saved = record['inference'].get('known_K', {}).get('by_information', {})
        for information in ('Louis', 'OPG'):
            intervals[cell, 'dmm', information].append(saved.get(information, {}))
        row = rows['compositional']
        if row.get('point_valid'):
            X, _ = reconstruct(task)
            external = parameter_inference(X, row, true_pi, true_alpha)['by_information']
        else:
            external = {k: {'valid_inference': False,
                'error': 'Saved Compositional point does not pass prespecified external stationarity checks; no interval certified'}
                for k in ('Louis', 'OPG')}
        for information in ('Louis', 'OPG'):
            intervals[cell, 'compositional', information].append(external.get(information, {}))
        if (index+1) % 100 == 0:
            print(f'Assessed {index+1}/600 saved fits; {time.perf_counter()-started:.1f}s', flush=True)
    report = {'configuration': config, 'cells': cell_info, 'test_data': test_metadata,
              'parameter_and_density_summary': [], 'interval_summary': [], 'paired_comparisons': []}
    for key, statuses in sorted(status.items()):
        cell, method = key
        ds = densities[key]
        row = {'cell': cell, 'method': method, 'attempted': len(statuses),
               'finite_density': len(ds), 'saved_point_valid': sum(r['saved_point_valid'] for r in statuses),
               'likelihood_stationary': sum(r['likelihood_stationary'] is True for r in statuses),
               'native_converged_true': sum(r['native_converged'] is True for r in statuses),
               'native_converged_false': sum(r['native_converged'] is False for r in statuses)}
        if ds:
            vals = [r['KL'] for r in ds]
            row.update(mixture_KL_mean=float(np.mean(vals)),
                       mixture_KL_training_MCSE_conditional_on_test=mcse(vals),
                       mixture_KL_common_test_integration_MCSE=mcse(test_aggregates[key]/len(ds)),
                       mean_per_fit_test_integration_MCSE=float(np.mean([r['test_integration_MCSE'] for r in ds])))
        if points[key]:
            row.update(point_summary(points[key]))
        report['parameter_and_density_summary'].append(row)
    for (cell, method, information), items in sorted(intervals.items()):
        report['interval_summary'].append({'cell': cell, 'method': method, 'information': information,
            'provenance': 'saved original evaluator' if method == 'dmm' else 'external common evaluator at unchanged saved estimates',
            **interval_summary(items, len(items))})
    # Paired coverage is evaluated only on the common valid interval subset.
    report['paired_interval_comparisons'] = []
    for cell in sorted(cell_info):
        for information in ('Louis', 'OPG'):
            a, b = intervals[cell, 'dmm', information], intervals[cell, 'compositional', information]
            common = [(x, y) for x, y in zip(a, b) if x.get('valid_inference') and y.get('valid_inference')]
            comparisons = []
            if common:
                for j, name in enumerate(common[0][0]['names']):
                    cover_differences = [int(x['raw_lower'][j] <= x['truth'][j] <= x['raw_upper'][j])
                                         -int(y['raw_lower'][j] <= y['truth'][j] <= y['raw_upper'][j]) for x, y in common]
                    comparisons.append({'parameter': name, 'DMM_minus_Compositional_raw_coverage': float(np.mean(cover_differences)),
                        'paired_MCSE': mcse(cover_differences),
                        'max_absolute_SE_difference': float(max(abs(x['se'][j]-y['se'][j]) for x,y in common))})
            report['paired_interval_comparisons'].append({'cell':cell, 'information':information,
                'common_valid':len(common), 'parameters':comparisons})
    for key, items in sorted(paired.items()):
        cell, method = key
        result = {'cell': cell, 'comparator': method, 'paired_returned': len(items), 'metrics': {}}
        for metric in items[0]:
            if metric == 'id':
                continue
            values = [r[metric] for r in items]
            se = mcse(values); mean = float(np.mean(values))
            result['metrics'][metric] = {'mean_difference': mean, 'training_MCSE_conditional_on_test': se,
                'approximate_95_MC_interval': [mean-1.96*se, mean+1.96*se]}
        result['common_test_integration_MCSE_KL_difference'] = mcse(paired_aggregates[key]/len(items))
        report['paired_comparisons'].append(result)
    report['elapsed_seconds'] = time.perf_counter()-started
    report['peak_RSS_MiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    report['address_space_limit_bytes'] = resource.getrlimit(resource.RLIMIT_AS)[0]
    report['coverage_capabilities'] = {
        'dmm': 'Louis and OPG intervals already saved; known-K conditional inference.',
        'compositional': 'Common Louis/OPG evaluator applied to unchanged validated estimates; not native package intervals.',
        'gdmm_ndmm_vdmm_hard_dmm': 'No comparable native intervals retained; coverage N/A, not zero. No MLE covariance attached to non-MLE estimates.',
        'gmm_alr_gmm_ilr': 'Mixture-density KL available; Dirichlet alpha/tau parameters are not GMM estimands. No interval comparison without a separately validated common-estimand procedure.',
        'kmeans_ward_spectral': 'Assignments alone do not specify a predictive density or parameter intervals; KL and parameter coverage N/A.'}
    write_json(output/'analysis.json', report)
    write_json(output/'replicate_metrics.json', {
        'points': [{'cell':c,'method':m,'records':v} for (c,m),v in sorted(points.items()) if v],
        'densities': [{'cell':c,'method':m,'records':v} for (c,m),v in sorted(densities.items())],
        'flags': [{'cell':c,'method':m,'records':v} for (c,m),v in sorted(status.items())]})
    write_json(output/'input_manifest.json', manifest)
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[path.name]:
            raise ValueError('A saved input changed during analysis')
    lines = ['SAVED-OUTPUT ESTIMATION AND DENSITY COMPARISON',
             'Known K. Lower RMSE/KL is better. All finite native outputs retained.',
             'No model fitting or modification of saved estimates. Coverage N/A is not failure.',
             'Mixture KL uses 20,000 independent common test draws per cell, with ALR/ILR Jacobians.',
             'Training Monte Carlo and shared test-integration uncertainty are distinct.', '']
    for c in sorted(cell_info):
        lines.extend([f'CELL {c}: {cell_info[c]}', 'method             n    tau_RMSE   alpha_RMSE  mixture_KL   train_MCSE  test_MCSE'])
        for row in report['parameter_and_density_summary']:
            if row['cell'] != c:
                continue
            kinds = row.get('by_kind', {})
            vals = [kinds.get(k, {}).get('pooled_parameter_RMSE') for k in ('tau','alpha')]
            textvals = ['N/A' if v is None else f'{v:.5g}' for v in vals]
            lines.append(f"{row['method']:18s} {row['finite_density']:3d} {textvals[0]:>11s} {textvals[1]:>11s} "
                         f"{row.get('mixture_KL_mean',float('nan')):11.5g} {row.get('mixture_KL_training_MCSE_conditional_on_test',float('nan')):11.4g} "
                         f"{row.get('mixture_KL_common_test_integration_MCSE',float('nan')):11.4g}")
        for row in report['interval_summary']:
            if row['cell'] == c and row['information'] == 'Louis':
                tau = [v for v in row['parameter'] if v['kind'] == 'tau']
                lines.append(f"Louis {row['method']}: {row['valid']}/100 valid; tau raw coverages {[v['raw_coverage'] for v in tau]}")
        lines.append('')
    (output/'analysis.txt').write_text('\n'.join(lines)+'\n')
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, previous)
    print(output, flush=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-size', type=int, default=20000)
    parser.add_argument('--max-seconds', type=int, default=1200)
    args = parser.parse_args()
    run(args.test_size, args.max_seconds)
