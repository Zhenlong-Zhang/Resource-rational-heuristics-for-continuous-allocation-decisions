"""Exact directed price-domain screen for one five-condition design."""
from fractions import Fraction as F
from itertools import permutations
from . import first_shown_menu, first_shown_menu_reference, optimization_timing
from .strategy_cards import menu_costs

CONDITIONS = ('C1', 'C2', 'C3', 'C4', 'C5')
CARDS = ('E', 'G', 'Q', 'L', 'F', 'H')
BANDS = ((F(1, 10000), F(1, 1000)), (F(1, 2000), F(1, 500)))
STRESS = (F(), F(1, 100))


def duration_box(rows):
    """Sufficient certificates over shared durations [1/2, 2] and each price band.

    Time operands are affine in the common duration, so each directed lower
    margin is bilinear in price and duration and its rectangle minimum is at a corner.
    """
    means = [menu_costs.reduce_rows(optimization_timing.at_duration(rows, u))
             for u in (F(1, 2), F(2))]
    certificates = []
    for assignment in permutations(CARDS, 5):
        endpoints = [inequalities(m, assignment) for m in means]
        if any(a[0] != b[0] or a[2:] != b[2:] for a, b in zip(*endpoints)):
            raise ValueError('Duration changed GPA or comparison identity')
        margins = [min(gap-rho*time for endpoint in endpoints
                       for gap, time, *_ in endpoint for rho in band) for band in BANDS]
        if any(x > 0 for x in margins):
            certificates.append({'assignment': dict(zip(CONDITIONS, assignment)),
                                 'minimumMargins': list(map(str, margins)),
                                 'fullRectangle': [x > 0 for x in margins]})
    return {'duration': ['1/2', '2'], 'bands': [[str(x) for x in b] for b in BANDS],
            'assignmentsChecked': 720, 'certificates': certificates,
            'scope': 'shared duration; failed certificate remains unknown; conditional source intervals'}


def _member(means, condition, card):
    return means[condition]['N' if card == 'F' else card]


def inequalities(means, assignment):
    values = []
    for condition, card in zip(CONDITIONS, assignment):
        chosen = _member(means, condition, card)
        for other in CARDS:
            if other != card:
                gap, time = menu_costs.directed(chosen, _member(means, condition, other))
                values.append((gap[0], time[1], condition, card, other))
    return values


def region(inequalities, domain=STRESS):
    lower, upper = domain
    lower_open = upper_open = False
    for gap, time, *_ in inequalities:
        if time == 0:
            if gap <= 0:
                return None
        elif time > 0:
            threshold = gap/time
            if threshold < upper:
                upper, upper_open = threshold, True
            elif threshold == upper:
                upper_open = True
        else:
            threshold = gap/time
            if threshold > lower:
                lower, lower_open = threshold, True
            elif threshold == lower:
                lower_open = True
    if lower > upper or lower == upper and (lower_open or upper_open):
        return None
    return {'lower': str(lower), 'lowerOpen': lower_open, 'upper': str(upper), 'upperOpen': upper_open}


def evaluate(rows):
    """Rows are already independently checked and use one common duration grant."""
    menu = first_shown_menu.evaluate(rows)
    extra = first_shown_menu_reference.verify(rows, menu)
    means = menu_costs.reduce_rows(rows)
    points = {'zero': F(), 'decimal_0.0001': F(1, 10000), 'decimal_0.001': F(1, 1000),
              'binary64_0.001': F.from_float(.001), 'decimal_0.002': F(1, 500)}
    point_winners = {}
    for name, price in points.items():
        winners = {}
        for condition in CONDITIONS:
            winners[condition] = [card for card in CARDS if all(
                menu_costs.strictly_better(_member(means, condition, card), _member(means, condition, other), price)
                for other in CARDS if other != card)]
        complete = all(len(x) == 1 for x in winners.values())
        point_winners[name] = {'price': str(price), 'winners': winners,
                               'allDistinct': len({x[0] for x in winners.values()}) == 5 if complete else None}
    certified, audit = [], []
    for assignment in permutations(CARDS, 5):
        proof = inequalities(means, assignment)
        span = region(proof)
        at_start = min(proof, key=lambda x: x[0]-BANDS[0][0]*x[1])
        audit.append({'assignment': dict(zip(CONDITIONS, assignment)),
                      'status': 'CERTIFIED_REGION' if span is not None else 'NOT_CERTIFIED_UNKNOWN',
                      'limitingAt0001': {'condition': at_start[2], 'card': at_start[3], 'rival': at_start[4],
                                         'lowerMargin': str(at_start[0]-BANDS[0][0]*at_start[1])}})
        if span is None:
            continue
        margins = [min(gap-price*time for gap, time, *_ in proof for price in band) for band in BANDS]
        start = BANDS[0][0]
        lo, hi = F(span['lower']), F(span['upper'])
        starts = (lo < start or lo == start and not span['lowerOpen']) and (
            start < hi or start == hi and not span['upperOpen'])
        certified.append({'assignment': dict(zip(CONDITIONS, assignment)), 'region': span,
                          'fullBand': [x > 0 for x in margins], 'minimumMargins': list(map(str, margins)),
                          'reachFrom0001': {'upper': span['upper'], 'upperOpen': span['upperOpen']} if starts else None})
    return {'schema': 'optimization-one-design-v1', 'menu': menu, 'menuCheck': extra,
            'pointComparisons': point_winners, 'certifiedAssignments': certified,
            'assignmentAudit': audit, 'assignmentsChecked': 720,
            'scope': 'equal omitted-cost differences and supplied duration grant; no human-time inference'}
