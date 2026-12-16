"""Independent directed one-root zero-price comparison reader."""
from fractions import Fraction as F


def verify(intervals, output):
    pairs = (('F1', 'Q'), ('F1', 'F3'), ('PI4', 'Q'), ('PI5', 'Q'), ('Q', 'F3'))
    if set(intervals) != {'F1', 'Q', 'F3', 'PI4', 'PI5'} or len(output['rows']) != 5:
        raise ValueError('Wrong comparison roster')
    for row, (left, right) in zip(output['rows'], pairs):
        a, b = tuple(map(F, intervals[left])), tuple(map(F, intervals[right]))
        if a[0] > a[1] or b[0] > b[1]:
            raise ValueError('Reversed bound')
        expected = (a[0]-b[1], a[1]-b[0])
        if (row['left'] != left or row['right'] != right or row['difference'] != list(map(str, expected)) or
                row['strictlyLess'] is not (a[1] < b[0]) or
                row['strictlyGreater'] is not (a[0] > b[1])):
            raise ValueError('Independent directed comparison differs')
    return {'status': 'PASS', 'scope': 'independent directed comparisons, not input authentication'}
