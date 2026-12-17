"""Independent exact ranking check on already verified conditional cases."""
from fractions import Fraction as F
from .optimization_roots import specifications


def verify(cases, result, recipe, band):
    specs = specifications(recipe)
    pairs = {(a, b) for a in specs if specs[a]['condition'] == 'C2'
             for b in specs if specs[b]['condition'] == 'C3'}
    ids = [(x['c2'], x['c3']) for x in cases]
    if band not in (0, 1) or len(ids) != len(set(ids)) or any(x not in pairs for x in ids):
        raise ValueError('Invalid case roster')
    durations = {x['symbolicSeconds'] for x in cases}
    if len(durations) > 1:
        raise ValueError('Mixed timing assumptions')
    preference = ('E', 'G', 'Q', 'L', 'F', 'H')
    candidates, reaches = [], []
    for case in cases:
        if case['status'] == 'UNKNOWN':
            continue
        if case['status'] != 'CHECKED_CONDITIONAL':
            raise ValueError('Unknown case status')
        a, b = specs[case['c2']], specs[case['c3']]
        distance = (F(abs(int(a['centres'][1]-a['centres'][0])-30), 10) +
                    F(abs(int(b['centres'][1]-b['centres'][0])-20), 10) +
                    F(abs(b['spreads'][0]-18), 6))
        for entry in case['result']['certifiedAssignments']:
            choice = tuple(preference.index(entry['assignment'][c]) for c in ('C1', 'C2', 'C3', 'C4', 'C5'))
            item = {'c2': case['c2'], 'c3': case['c3'], 'assignment': entry['assignment'],
                    'distanceGridSteps': str(distance), 'minimumMargin': entry['minimumMargins'][band],
                    'region': entry['region']}
            if entry['fullBand'][band]:
                candidates.append((F(item['minimumMargin']), distance, choice, item))
            if entry['reachFrom0001'] is not None:
                bound = entry['reachFrom0001']
                reaches.append((F(bound['upper']), bool(bound['upperOpen']), distance, choice, item))
    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
    reaches.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
    ties = {}
    for margin, distance, preference, item in candidates:
        ties.setdefault((margin, distance, preference), []).append(item)
    complete = set(ids) == pairs and all(x['status'] == 'CHECKED_CONDITIONAL' for x in cases)
    expected = {'schema': 'optimization-grid-ranking-v1', 'bandIndex': band,
                'status': 'COMPLETE_BOUNDS_NOT_GLOBAL_OPTIMUM' if complete else 'PARTIAL_UNKNOWN',
                'designsPresent': len(ids), 'designsExpected': 150,
                'fullBandCertifiedByLowerBound': [x[3] for x in candidates],
                'equalSupportGroups': [group for group in ties.values() if len(group) > 1],
                'bestCertifiedReachFrom0001': ([x[4] for x in reaches if x[:4] == reaches[0][:4]]
                                               if complete and not candidates and reaches else None),
                'unresolvedCompetitorsRemain': True,
                'scope': 'ranking of certified lower bounds only; no global-optimality or continuum-duration claim'}
    if result != expected:
        raise ValueError('Independent ranking differs')
    return {'status': 'PASS', 'scope': 'conditional ranking arithmetic, not source authentication'}
