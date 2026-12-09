"""Independent reader for exact fixed-design menu comparisons."""
from collections import defaultdict
from fractions import Fraction

CARDS = ('E', 'G', 'H', 'L', 'Q', 'N')
CONDITIONS = ('C1', 'C2', 'C3', 'C4', 'C5')


def _parse(value):
    if type(value) is not list or len(value) != 2:
        raise ValueError('Expected bounds')
    lo, hi = (Fraction(x) for x in value)
    if lo > hi:
        raise ValueError('Invalid bounds')
    return lo, hi


def verify(rows, output):
    groups = defaultdict(dict)
    for row in rows:
        if type(row) is not dict or set(row) != {'condition', 'variant', 'main', 'card', 'gpa', 'seconds'}:
            raise ValueError('Unexpected row')
        condition, v, main, card = row['condition'], row['variant'], row['main'], row['card']
        if (condition not in CONDITIONS or card not in CARDS or type(v) is not int or not 0 <= v < 9 or
                type(main) is not int or not 1 <= main <= 10 or (v, main) in groups[condition, card]):
            raise ValueError('Bad or duplicate root')
        value, time = _parse(row['gpa']), _parse(row['seconds'])
        if time[0] < 0:
            raise ValueError('Negative time')
        groups[condition, card][v, main] = value, time
    if set(groups) != {(c, card) for c in CONDITIONS for card in CARDS}:
        raise ValueError('Missing condition/card')
    expected = {(v, m) for v in range(9) for m in range(1, 11)}
    if any(set(group) != expected for group in groups.values()):
        raise ValueError('Missing root')
    means = {}
    for key, group in groups.items():
        means[key] = tuple(tuple(sum((item[i][j] for item in group.values()), Fraction()) / 90
                                 for j in (0, 1)) for i in (0, 1))
    maximum, point = Fraction.from_float(.01), Fraction.from_float(.001)
    if output['pointPrice'] != str(point) or output['maximumPrice'] != str(maximum):
        raise ValueError('Price identity differs')
    for condition in CONDITIONS:
        for card in CARDS:
            row = output['conditions'][condition][card]
            (glo, ghi), (tlo, thi) = means[condition, card]
            if _parse(row['gpa']) != (glo, ghi) or _parse(row['seconds']) != (tlo, thi):
                raise ValueError('Mean differs')
            inequalities = []
            for opponent in CARDS:
                if opponent != card:
                    (olo, ohi), (otlo, othi) = means[condition, opponent]
                    inequalities.append((glo - ohi, thi - otlo))
            for field, rho in (('strictAtZero', Fraction()), ('strictAtPoint', point)):
                if row[field] is not all(g-rho*t > 0 for g, t in inequalities):
                    raise ValueError('Point comparison differs')
            candidates_low, candidates_high = [(Fraction(), False)], [(maximum, False)]
            feasible = True
            for g, t in inequalities:
                if t == 0:
                    feasible = feasible and g > 0
                elif t > 0:
                    candidates_high.append((g/t, True))
                else:
                    candidates_low.append((g/t, True))
            low = max(x[0] for x in candidates_low)
            high = min(x[0] for x in candidates_high)
            low_open = any(x == low and flag for x, flag in candidates_low)
            high_open = any(x == high and flag for x, flag in candidates_high)
            if not feasible or low > high or low == high and (low_open or high_open):
                expected_region = None
            else:
                expected_region = {'lower': str(low), 'lowerOpen': low_open,
                                   'upper': str(high), 'upperOpen': high_open}
            if row['sufficientPriceRegion'] != expected_region:
                raise ValueError('Price region differs')
    return {'status': 'PASS', 'scope': 'independent interval reduction; upstream identities not authenticated'}
