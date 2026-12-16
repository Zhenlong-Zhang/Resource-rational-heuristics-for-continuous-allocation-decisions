"""Independent check of joint distinct-winner interval intersections."""
from fractions import Fraction
from itertools import product
import copy
from . import first_shown_menu_reference
from .strategy_cards import menu_costs_reference

CONDITIONS = ('C1', 'C2', 'C3', 'C4', 'C5')
CARDS = ('E', 'G', 'H', 'L', 'Q', 'F')


def verify(output, base, changed):
    expected_pairs = {(a, b) for a in ('C2-0', 'C2-gap')
                      for b in ('C3-0', 'C3-gap', 'C3-wide', 'C3-both')}
    if len(output['combinations']) != 8 or {(x['c2'], x['c3']) for x in output['combinations']} != expected_pairs:
        raise ValueError('Incomplete design comparisons')
    for combination in output['combinations']:
        c2, c3 = combination['c2'], combination['c3']
        selected = [row for row in base if not ((c2 != 'C2-0' and row['condition'] == 'C2') or
                                                (c3 != 'C3-0' and row['condition'] == 'C3'))]
        if c2 != 'C2-0':
            selected += changed[c2]
        if c3 != 'C3-0':
            selected += changed[c3]
        if combination.get('status') == 'UNKNOWN':
            if set(combination) != {'c2', 'c3', 'status', 'scope'} or len(selected) >= 2700:
                raise ValueError('Unknown combination cannot contain a ranking')
            continue
        if combination.get('status') != 'CHECKED_CONDITIONAL':
            raise ValueError('Invalid combination status')
        if len(selected) != 2700:
            raise ValueError('Incomplete source rows')
        checked_menu = combination['menu']
        first_shown_menu_reference.verify(selected, checked_menu)
        reconstructed = copy.deepcopy(checked_menu)
        reconstructed['schema'] = 'fixed-design-six-menu-interval-v1'
        for values in reconstructed['conditions'].values():
            values['N'] = values.pop('F')
        menu_costs_reference.verify(selected, reconstructed)
        menu = checked_menu['conditions']
        if set(combination['pointComparisons']) != {'strictAtZero', 'strictAt0001', 'strictAtPoint'}:
            raise ValueError('Missing price comparison')
        for field, observed in combination['pointComparisons'].items():
            winners = {c: [k for k in CARDS if menu[c][k][field]] for c in CONDITIONS}
            complete = all(len(x) == 1 for x in winners.values())
            distinct = len({x[0] for x in winners.values()}) == 5 if complete else None
            if observed != {'winners': winners, 'allDistinct': distinct}:
                raise ValueError('Point winner comparison mismatch')
        expected = {}
        for members in product(CARDS, repeat=5):
            if len(set(members)) != 5:
                continue
            regions = [menu[c][member]['sufficientPriceRegion'] for c, member in zip(CONDITIONS, members)]
            if any(r is None for r in regions):
                continue
            lows = [(Fraction(r['lower']), bool(r['lowerOpen'])) for r in regions]
            highs = [(Fraction(r['upper']), bool(r['upperOpen'])) for r in regions]
            lower, upper = max(x for x, _ in lows), min(x for x, _ in highs)
            lower_open = any(x == lower and flag for x, flag in lows)
            upper_open = any(x == upper and flag for x, flag in highs)
            if lower < upper or lower == upper and not (lower_open or upper_open):
                expected[members] = {'lower': str(lower), 'lowerOpen': lower_open,
                                     'upper': str(upper), 'upperOpen': upper_open}
        actual = {}
        for item in combination['distinctSufficientRegions']:
            assignment = item['assignment']
            if set(assignment) != set(CONDITIONS):
                raise ValueError('Incomplete winner assignment')
            key = tuple(assignment[c] for c in CONDITIONS)
            if key in actual:
                raise ValueError('Duplicate assignment')
            actual[key] = item['region']
        if actual != expected:
            raise ValueError('Joint strict price regions differ')
    return {'status': 'PASS', 'scope': 'independent joint intersection of checked sufficient regions'}
