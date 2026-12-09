"""Exact interval comparisons for precommitted fixed-design strategies.

Each input must already represent the same scientific law, roots and cost
grant. This module does not authenticate inputs or establish human costs.
"""
from fractions import Fraction

CARDS = ('E', 'G', 'H', 'L', 'Q', 'N')
CONDITIONS = ('C1', 'C2', 'C3', 'C4', 'C5')
MAX_PRICE = Fraction.from_float(0.01)
POINT_PRICE = Fraction.from_float(0.001)


def interval(value):
    if type(value) is not list or len(value) != 2:
        raise ValueError('Expected interval endpoints')
    low, high = map(Fraction, value)
    if low > high:
        raise ValueError('Reversed interval')
    return low, high


def encode(value):
    return [str(value[0]), str(value[1])]


def reduce_rows(rows):
    """Average each admitted card over all 90 fixed roots per condition."""
    expected = {(c, v, m, card) for c in CONDITIONS for v in range(9)
                for m in range(1, 11) for card in CARDS}
    found = {}
    for row in rows:
        if type(row) is not dict or set(row) != {'condition', 'variant', 'main', 'card', 'gpa', 'seconds'}:
            raise ValueError('Exact score row fields required')
        if type(row['variant']) is not int or type(row['main']) is not int:
            raise ValueError('Integer root coordinates required')
        key = row['condition'], row['variant'], row['main'], row['card']
        if key not in expected or key in found:
            raise ValueError('Foreign or duplicate scientific coordinate')
        gpa, seconds = interval(row['gpa']), interval(row['seconds'])
        if seconds[0] < 0:
            raise ValueError('Negative personal time')
        found[key] = gpa, seconds
    if set(found) != expected:
        raise ValueError('Complete 450-root by six-card roster required')
    result = {}
    for condition in CONDITIONS:
        result[condition] = {}
        for card in CARDS:
            values = [found[condition, v, m, card] for v in range(9) for m in range(1, 11)]
            result[condition][card] = tuple(
                (sum((value[i][0] for value in values), Fraction()) / 90,
                 sum((value[i][1] for value in values), Fraction()) / 90)
                for i in (0, 1))
    return result


def directed(first, second):
    g1, t1 = first
    g2, t2 = second
    return (g1[0]-g2[1], g1[1]-g2[0]), (t1[0]-t2[1], t1[1]-t2[0])


def strictly_better(first, second, price):
    gap, time = directed(first, second)
    return gap[0] - price*time[1] > 0


def strict_region(member, other_members, maximum=MAX_PRICE):
    """Intersect directed sufficient inequalities, retaining open boundaries."""
    if maximum < 0:
        raise ValueError('Nonnegative maximum price required')
    lower, upper = Fraction(), maximum
    lower_open, upper_open = False, False
    for other in other_members:
        gap, time = directed(member, other)
        g, t = gap[0], time[1]
        if t == 0:
            if g <= 0:
                return None
        elif t > 0:
            bound = g/t
            if bound < upper:
                upper, upper_open = bound, True
            elif bound == upper:
                upper_open = True
        else:
            bound = g/t
            if bound > lower:
                lower, lower_open = bound, True
            elif bound == lower:
                lower_open = True
    if lower > upper or lower == upper and (lower_open or upper_open):
        return None
    return {'lower': str(lower), 'lowerOpen': lower_open,
            'upper': str(upper), 'upperOpen': upper_open}


def evaluate(rows):
    data = reduce_rows(rows)
    conditions = {}
    for condition in CONDITIONS:
        members = data[condition]
        values = {}
        for card in CARDS:
            other = [members[x] for x in CARDS if x != card]
            values[card] = {'gpa': encode(members[card][0]), 'seconds': encode(members[card][1]),
                            'strictAtZero': all(strictly_better(members[card], x, Fraction()) for x in other),
                            'strictAtPoint': all(strictly_better(members[card], x, POINT_PRICE) for x in other),
                            'sufficientPriceRegion': strict_region(members[card], other)}
        conditions[condition] = values
    return {'schema': 'fixed-design-six-menu-interval-v1', 'conditions': conditions,
            'pointPrice': str(POINT_PRICE), 'maximumPrice': str(MAX_PRICE),
            'scope': 'conditional comparisons of supplied intervals, not historical input authentication'}
