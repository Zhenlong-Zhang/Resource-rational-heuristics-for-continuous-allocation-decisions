"""Independent exact reader for all distinct assignments and price regions."""
import copy
from fractions import Fraction as F
from itertools import product
from . import first_shown_menu_reference
from .strategy_cards import menu_costs_reference

C = ('C1', 'C2', 'C3', 'C4', 'C5')
CARDS = ('E', 'G', 'Q', 'L', 'F', 'H')


def verify(rows, result):
    menu = result['menu']
    first_shown_menu_reference.verify(rows, menu)
    original = copy.deepcopy(menu)
    original['schema'] = 'fixed-design-six-menu-interval-v1'
    for condition in C:
        original['conditions'][condition]['N'] = original['conditions'][condition].pop('F')
    menu_costs_reference.verify(rows, original)
    groups = {}
    for row in rows:
        groups.setdefault((row['condition'], 'F' if row['card'] == 'N' else row['card']), []).append(row)
    if set(groups) != {(c, k) for c in C for k in CARDS}:
        raise ValueError('Incomplete source groups')
    means = {}
    for key, group in groups.items():
        if len(group) != 90 or {(x['variant'], x['main']) for x in group} != {
                (v, m) for v in range(9) for m in range(1, 11)}:
            raise ValueError('Incomplete root group')
        means[key] = tuple(tuple(sum((F(row[field][i]) for row in group), F())/90 for i in (0, 1))
                           for field in ('gpa', 'seconds'))
    points = {'zero': F(), 'decimal_0.0001': F(1, 10000), 'decimal_0.001': F(1, 1000),
              'binary64_0.001': F.from_float(.001), 'decimal_0.002': F(1, 500)}
    if set(result['pointComparisons']) != set(points) or result['assignmentsChecked'] != 720:
        raise ValueError('Price or assignment roster')
    for name, price in points.items():
        winners = {}
        for condition in C:
            winners[condition] = []
            for card in CARDS:
                (g, _), (_, time) = means[condition, card]
                if all(g-means[condition, rival][0][1] - price*(time-means[condition, rival][1][0]) > 0
                       for rival in CARDS if rival != card):
                    winners[condition].append(card)
        complete = all(len(x) == 1 for x in winners.values())
        distinct = len({x[0] for x in winners.values()}) == 5 if complete else None
        if result['pointComparisons'][name] != {'price': str(price), 'winners': winners, 'allDistinct': distinct}:
            raise ValueError('Independent point comparison differs')
    expected, expected_audit = {}, {}
    for assignment in product(CARDS, repeat=5):
        if len(set(assignment)) != 5:
            continue
        checks = []
        for condition, card in zip(C, assignment):
            (g, _), (_, t) = means[condition, card]
            for rival in CARDS:
                if rival != card:
                    checks.append((g-means[condition, rival][0][1], t-means[condition, rival][1][0],
                                   condition, card, rival))
        lows, highs, feasible = [(F(), False)], [(F(1, 100), False)], True
        for gap, time, *_ in checks:
            if time > 0:
                highs.append((gap/time, True))
            elif time < 0:
                lows.append((gap/time, True))
            elif gap <= 0:
                feasible = False
        lo, hi = max(x for x, _ in lows), min(x for x, _ in highs)
        lo_open = any(x == lo and flag for x, flag in lows)
        hi_open = any(x == hi and flag for x, flag in highs)
        valid = feasible and not (lo > hi or lo == hi and (lo_open or hi_open))
        limiting = min(checks, key=lambda x: x[0]-F(1, 10000)*x[1])
        expected_audit[assignment] = {'assignment': dict(zip(C, assignment)),
            'status': 'CERTIFIED_REGION' if valid else 'NOT_CERTIFIED_UNKNOWN',
            'limitingAt0001': {'condition': limiting[2], 'card': limiting[3], 'rival': limiting[4],
                               'lowerMargin': str(limiting[0]-F(1, 10000)*limiting[1])}}
        if not valid:
            continue
        spans = ((F(1, 10000), F(1, 1000)), (F(1, 2000), F(1, 500)))
        margins = [min(gap - price*time for gap, time, *_ in checks for price in band) for band in spans]
        start = spans[0][0]
        starts = (lo < start or lo == start and not lo_open) and (start < hi or start == hi and not hi_open)
        expected[assignment] = {'assignment': dict(zip(C, assignment)),
            'region': {'lower': str(lo), 'lowerOpen': lo_open, 'upper': str(hi), 'upperOpen': hi_open},
            'fullBand': [x > 0 for x in margins], 'minimumMargins': list(map(str, margins)),
            'reachFrom0001': {'upper': str(hi), 'upperOpen': hi_open} if starts else None}
    actual = {}
    for item in result['certifiedAssignments']:
        key = tuple(item['assignment'][c] for c in C)
        if key in actual:
            raise ValueError('Duplicate assignment')
        actual[key] = item
    if actual != expected:
        raise ValueError('Independent price-domain assignment differs')
    actual_audit = {}
    for item in result['assignmentAudit']:
        key = tuple(item['assignment'][c] for c in C)
        if key in actual_audit:
            raise ValueError('Duplicate assignment audit')
        actual_audit[key] = item
    if actual_audit != expected_audit:
        raise ValueError('Independent assignment audit differs')
    return {'status': 'PASS', 'scope': 'independent 720 assignments; conditional on admitted root rows'}
