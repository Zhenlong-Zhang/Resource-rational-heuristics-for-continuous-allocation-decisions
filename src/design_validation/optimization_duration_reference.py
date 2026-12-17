"""Independent rectangle check for conditional shared-duration certificates."""
from fractions import Fraction as F
from itertools import product
from . import optimization_timing
from .strategy_cards import menu_costs


def verify(rows, result):
    conditions = ('C1', 'C2', 'C3', 'C4', 'C5')
    cards = ('E', 'G', 'Q', 'L', 'F', 'H')
    bands = ((F(1, 10000), F(1, 1000)), (F(1, 2000), F(1, 500)))
    means = [menu_costs.reduce_rows(optimization_timing.at_duration(rows, x))
             for x in (F(1, 2), F(2))]
    certified = []
    for assignment in product(cards, repeat=5):
        if len(set(assignment)) != 5:
            continue
        margins = []
        for lo, hi in bands:
            values = []
            for mean, price in product(means, (lo, hi)):
                for condition, chosen in zip(conditions, assignment):
                    a = mean[condition]['N' if chosen == 'F' else chosen]
                    for rival in cards:
                        if rival == chosen:
                            continue
                        b = mean[condition]['N' if rival == 'F' else rival]
                        gap, cost = menu_costs.directed(a, b)
                        values.append(gap[0] - price * cost[1])
            margins.append(min(values))
        if any(x > 0 for x in margins):
            certified.append({'assignment': dict(zip(conditions, assignment)),
                              'minimumMargins': list(map(str, margins)),
                              'fullRectangle': [x > 0 for x in margins]})
    if (result['duration'] != ['1/2', '2'] or
            result['bands'] != [[str(x) for x in band] for band in bands] or
            result['scope'] != 'shared duration; failed certificate remains unknown; conditional source intervals' or
            result['assignmentsChecked'] != 720 or result['certificates'] != certified):
        raise ValueError('Shared-duration rectangle mismatch')
    return {'status': 'CHECKED_CONDITIONAL', 'assignmentsChecked': 720}
