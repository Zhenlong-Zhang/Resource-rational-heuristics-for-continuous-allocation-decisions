"""Conditional parameter-grid screening and explicit evidence-limited ranking."""
from fractions import Fraction as F
from . import (optimization_duration_reference, optimization_roots, optimization_screen,
               optimization_screen_reference, optimization_timing)

PREFERENCE = ('E', 'G', 'Q', 'L', 'F', 'H')


def evaluate(common, c2_data, c3_data, c2, c3, duration, recipe, admit):
    specs = optimization_roots.specifications(recipe)
    if c2 not in specs or c3 not in specs or specs[c2]['condition'] != 'C2' or specs[c3]['condition'] != 'C3':
        raise ValueError('A frozen C2 and C3 setting required')
    if F(duration) not in (F(1, 2), F(1), F(2)):
        raise ValueError('Declared common symbolic-duration member required')
    if not callable(admit):
        raise ValueError('Explicit source-admission check required')
    for data, expected in ((common, 'fixed-C1-C4-C5'), (c2_data, c2), (c3_data, c3)):
        if data.get('setting') != expected or not admit(data):
            raise ValueError('Setting label or caller source-admission differs')
    c2_rows, c3_rows = c2_data['rows'], c3_data['rows']
    common_rows = common['rows']
    all_rows = common_rows + c2_rows + c3_rows
    if (any(x['condition'] not in ('C1', 'C4', 'C5') for x in common_rows) or
            any(x['condition'] != 'C2' for x in c2_rows) or any(x['condition'] != 'C3' for x in c3_rows)):
        raise ValueError('Condition assignment differs')
    if len(all_rows) < 2700:
        return {'schema': 'optimization-grid-case-v1', 'c2': c2, 'c3': c3,
                'symbolicSeconds': str(F(duration)), 'status': 'UNKNOWN',
                'scope': 'missing or unresolved root values; no ranking'}
    rows = optimization_timing.at_duration(all_rows, duration)
    result = optimization_screen.evaluate(rows)
    result['independentCheck'] = optimization_screen_reference.verify(rows, result)
    result['sharedDurationBox'] = optimization_screen.duration_box(all_rows)
    result['sharedDurationBoxCheck'] = optimization_duration_reference.verify(all_rows, result['sharedDurationBox'])
    return {'schema': 'optimization-grid-case-v1', 'c2': c2, 'c3': c3,
            'symbolicSeconds': str(F(duration)), 'status': 'CHECKED_CONDITIONAL', 'result': result,
            'screenInputRows': rows,
            'sourceBindings': [x['bindingSHA256'] for x in (common, c2_data, c3_data)],
            'scope': 'caller-admitted source rows; one illustrative duration point, not full-duration robustness'}


def rank(cases, recipe, band):
    specs = optimization_roots.specifications(recipe)
    if band not in (0, 1):
        raise ValueError('Engineering band index')
    roster = {(a, b) for a in specs if specs[a]['condition'] == 'C2'
              for b in specs if specs[b]['condition'] == 'C3'}
    ids = [(x['c2'], x['c3']) for x in cases]
    if len(ids) != len(set(ids)) or any(pair not in roster for pair in ids):
        raise ValueError('Duplicate or foreign design')
    durations = {x['symbolicSeconds'] for x in cases}
    if len(durations) > 1:
        raise ValueError('Mixed duration members')
    candidates, reaches = [], []
    for case in cases:
        if case.get('status') == 'UNKNOWN':
            continue
        if case.get('status') != 'CHECKED_CONDITIONAL':
            raise ValueError('Invalid case status')
        c2, c3 = specs[case['c2']], specs[case['c3']]
        d2 = c2['centres'][1]-c2['centres'][0]
        d3 = c3['centres'][1]-c3['centres'][0]
        distance = F(abs(int(d2)-30), 10)+F(abs(int(d3)-20), 10)+F(abs(c3['spreads'][0]-18), 6)
        for entry in case['result']['certifiedAssignments']:
            pref = tuple(PREFERENCE.index(entry['assignment'][c]) for c in optimization_screen.CONDITIONS)
            item = {'c2': case['c2'], 'c3': case['c3'], 'assignment': entry['assignment'],
                    'distanceGridSteps': str(distance), 'minimumMargin': entry['minimumMargins'][band],
                    'region': entry['region']}
            if entry['fullBand'][band]:
                candidates.append((F(item['minimumMargin']), distance, pref, item))
            if entry['reachFrom0001'] is not None:
                reach = entry['reachFrom0001']
                reaches.append((F(reach['upper']), bool(reach['upperOpen']), distance, pref, item))
    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
    reaches.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
    ties = {}
    for margin, distance, preference, item in candidates:
        ties.setdefault((margin, distance, preference), []).append(item)
    complete = set(ids) == roster and all(x['status'] == 'CHECKED_CONDITIONAL' for x in cases)
    return {'schema': 'optimization-grid-ranking-v1', 'bandIndex': band,
            'status': 'COMPLETE_BOUNDS_NOT_GLOBAL_OPTIMUM' if complete else 'PARTIAL_UNKNOWN',
            'designsPresent': len(ids), 'designsExpected': 150,
            'fullBandCertifiedByLowerBound': [x[3] for x in candidates],
            'equalSupportGroups': [group for group in ties.values() if len(group) > 1],
            'bestCertifiedReachFrom0001': ([x[4] for x in reaches if x[:4] == reaches[0][:4]]
                                           if complete and not candidates and reaches else None),
            'unresolvedCompetitorsRemain': True,
            'scope': 'ranking of certified lower bounds only; no global-optimality or continuum-duration claim'}
