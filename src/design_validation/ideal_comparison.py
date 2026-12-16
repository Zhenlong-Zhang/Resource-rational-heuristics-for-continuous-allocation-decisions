"""Directed zero-price comparisons for the same ideal-success root."""
from fractions import Fraction as F

PAIRS = (('F1', 'Q'), ('F1', 'F3'), ('PI4', 'Q'), ('PI5', 'Q'), ('Q', 'F3'))


def compare(intervals):
    if set(intervals) != {'F1', 'Q', 'F3', 'PI4', 'PI5'}:
        raise ValueError('Complete aligned one-root intervals required')
    values = {}
    for key, pair in intervals.items():
        lo, hi = map(F, pair)
        if lo > hi:
            raise ValueError('Reversed interval')
        values[key] = lo, hi
    rows = []
    for left, right in PAIRS:
        diff = (values[left][0]-values[right][1], values[left][1]-values[right][0])
        rows.append({'left': left, 'right': right, 'difference': list(map(str, diff)),
                     'strictlyLess': diff[1] < 0, 'strictlyGreater': diff[0] > 0})
    return {'schema': 'ideal-one-root-zero-price-comparisons-v1', 'rows': rows,
            'scope': 'conditional aligned ideal-success GPA; PI4/PI5 are upper relaxations, '
                     'not F4/F5 values; no time pricing, human or actual-failure inference'}
