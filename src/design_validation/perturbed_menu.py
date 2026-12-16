"""Eight conditional five-condition comparisons over checked root rows."""
from fractions import Fraction
from itertools import permutations
from . import first_shown_menu, first_shown_menu_reference

CONDITIONS = ('C1', 'C2', 'C3', 'C4', 'C5')
CARDS = ('E', 'G', 'H', 'L', 'Q', 'F')
CHOICES = (('C2-0', 'C2-gap'), ('C3-0', 'C3-gap', 'C3-wide', 'C3-both'))


def _intersect(regions):
    if any(r is None for r in regions):
        return None
    lo = max(Fraction(r['lower']) for r in regions)
    hi = min(Fraction(r['upper']) for r in regions)
    lo_open = any(Fraction(r['lower']) == lo and r['lowerOpen'] for r in regions)
    hi_open = any(Fraction(r['upper']) == hi and r['upperOpen'] for r in regions)
    if lo > hi or (lo == hi and (lo_open or hi_open)):
        return None
    return {'lower': str(lo), 'lowerOpen': lo_open, 'upper': str(hi), 'upperOpen': hi_open}


def evaluate(base, changed):
    if set(changed) != {'C2-gap', 'C3-gap', 'C3-wide', 'C3-both'}:
        raise ValueError('All four changed variants required')
    output = []
    for c2 in CHOICES[0]:
        for c3 in CHOICES[1]:
            selected = [row for row in base if not ((c2 != 'C2-0' and row['condition'] == 'C2') or
                                                     (c3 != 'C3-0' and row['condition'] == 'C3'))]
            if c2 != 'C2-0':
                selected += changed[c2]
            if c3 != 'C3-0':
                selected += changed[c3]
            if len(selected) < 2700:
                output.append({'c2': c2, 'c3': c3, 'status': 'UNKNOWN',
                               'scope': 'missing or unresolved root values; no ranking'})
                continue
            menu = first_shown_menu.evaluate(selected)
            extra = first_shown_menu_reference.verify(selected, menu)
            points = {}
            for field in ('strictAtZero', 'strictAt0001', 'strictAtPoint'):
                winners = {c: [card for card, value in menu['conditions'][c].items() if value[field]]
                           for c in CONDITIONS}
                resolved = all(len(x) == 1 for x in winners.values())
                points[field] = {'winners': winners, 'allDistinct':
                                 len({x[0] for x in winners.values()}) == 5 if resolved else None}
            regions = []
            for assignment in permutations(CARDS, 5):
                interval = _intersect([menu['conditions'][c][card]['sufficientPriceRegion']
                                       for c, card in zip(CONDITIONS, assignment)])
                if interval is not None:
                    regions.append({'assignment': dict(zip(CONDITIONS, assignment)), 'region': interval})
            output.append({'c2': c2, 'c3': c3, 'status': 'CHECKED_CONDITIONAL', 'menu': menu, 'extraCheck': extra,
                           'pointComparisons': points, 'distinctSufficientRegions': regions})
    return {'schema': 'perturbed-five-condition-menus-v1', 'combinations': output,
            'scope': 'conditional on checked source rows; screen, not independent holdout or historical parity'}
