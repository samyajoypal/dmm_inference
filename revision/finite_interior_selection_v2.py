"""Prospectively frozen finite-interior selection for the moderate benchmark.

V1 required a component's largest responsibility to be almost one. That is not
the same as requiring its *responsibility mass* to be supported on one point:
another component can retain positive responsibility for that observation.
V2 uses relative off-point mass, with the same 1e-6 tolerance, upper-bound and
positive radial-score guards. It does not certify a global maximum. Failed
non-boundary starts remain unresolved. All V1 and strict results are retained.
"""
from __future__ import annotations

from . import regular_local_selection as v1

POLICY_NAME = 'finite-interior-single-observation-support-v2'
RELATIVE_OTHER_MASS_TOLERANCE = 1e-6


def diagnose_single_observation_escape(X, start):
    report = v1.diagnose_single_observation_escape(X, start)
    report['v1_eligible'] = report['eligible']
    report['policy'] = POLICY_NAME
    if report['reason'] not in ('single_observation_upper_shape_concentration',
                                'concentration_checks_not_satisfied'):
        return report
    for component in report['components']:
        maximum = component['largest_responsibility']
        other = component['other_responsibility_mass']
        relative = other / maximum if maximum > 0 else None
        component['v1_eligible'] = component['eligible']
        component['relative_off_observation_mass'] = relative
        component['eligible'] = bool(
            relative is not None and 0 <= relative <= RELATIVE_OTHER_MASS_TOLERANCE
            and component['effective_count'] <= 1 + RELATIVE_OTHER_MASS_TOLERANCE
            and component['radial_precision_score'] > v1.RADIAL_SCORE_TOLERANCE)
    report['eligible'] = bool(report['components']) and all(
        row['eligible'] for row in report['components'])
    report['reason'] = ('single_observation_upper_shape_concentration'
                        if report['eligible'] else 'concentration_checks_not_satisfied')
    return report


def reassess_candidate(X, row):
    result = v1.reassess_candidate(X, row)
    result['v1_policy_valid'] = result['finite_interior_policy_valid']
    result['policy'] = POLICY_NAME
    result['blocking_reasons'] = [reason for reason in result['blocking_reasons']
                                  if reason != 'higher_failed_start_unresolved']
    diagnoses = []
    for previous in result['higher_failed_starts']:
        diagnosis = diagnose_single_observation_escape(X, row['starts'][previous['index']])
        diagnoses.append({**previous, **diagnosis})
        if not diagnosis['eligible']:
            result['blocking_reasons'].append('higher_failed_start_unresolved')
    result['higher_failed_starts'] = diagnoses
    result['blocking_reasons'] = sorted(set(result['blocking_reasons']))
    result['finite_interior_policy_valid'] = not result['blocking_reasons']
    return result
