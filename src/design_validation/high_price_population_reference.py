"""Independent integer-prefix reader for the finite-law projection."""
from fractions import Fraction
import math
import re

GRID = 1 << 53
NAMES = ('q', 'a', 'b', 'c', 'd')


def pair(value):
    return [str(value.numerator), str(value.denominator)]


def strict_counts(values):
    if type(values) is not list or len(values) != 100:
        raise ValueError('Expected complete CDF')
    parsed = []
    for text in values:
        if text in ('0x0.0p+0', '-0x0.0p+0'):
            parsed.append(Fraction())
            continue
        match = re.fullmatch(r'0x([01])\.([0-9a-f]{13})p([+-])(0|[1-9][0-9]{0,3})', text)
        if not match:
            raise ValueError('Noncanonical CDF spelling')
        exponent = int(match[4]) * (-1 if match[3] == '-' else 1)
        significand = int(match[1] + match[2], 16)
        if (match[4] == '0' and match[3] == '-') or not -1022 <= exponent <= 1023 or (match[1] == '0' and (exponent != -1022 or not significand)):
            raise ValueError('Noncanonical finite CDF')
        power = exponent - 52
        parsed.append(Fraction(significand << power) if power >= 0 else Fraction(significand, 1 << -power))
    if any(a > b for a, b in zip(parsed, parsed[1:])):
        raise ValueError('Decreasing CDF')
    edges = [0] + [min(GRID, (x.numerator*GRID+x.denominator-1)//x.denominator) for x in parsed[:-1]] + [GRID]
    counts = [b-a for a, b in zip(edges, edges[1:])]
    if any(n < 0 for n in counts) or sum(counts) != GRID:
        raise ValueError('Invalid strict-grid mass')
    return counts


def root_moments(a, b, budget, first, index):
    if (type(budget) is not int or budget <= 0 or first not in ('A', 'B') or
            type(index) is not int or not 0 <= index <= 1000 or
            any(len(x) != 100 or any(type(n) is not int or n < 0 for n in x) or sum(x) != GRID for x in (a, b))):
        raise ValueError('Invalid fixed root')
    left, right = (a, b) if first == 'A' else (b, a)
    totals = [sum(n*j**power for j, n in enumerate(right, 1)) for power in (0, 1, 2)]
    prefix, upper, lower = [0]*3, [0]*3, [0]*3
    for i, ni in enumerate(left, 1):
        equal = right[i-1]
        suffix = [totals[k]-prefix[k]-equal*i**k for k in (0, 1, 2)]
        below = (prefix[0], i*prefix[0]-prefix[1], i*i*prefix[0]-2*i*prefix[1]+prefix[2])
        above = (suffix[0], suffix[1]-i*suffix[0], suffix[2]-2*i*suffix[1]+i*i*suffix[0])
        for k in (0, 1, 2):
            upper[k] += ni*below[k]
            lower[k] += ni*above[k]
            prefix[k] += equal*i**k
    z = GRID*GRID
    values = (Fraction(upper[0]+lower[0], z), Fraction(1000*(upper[1]+lower[1]), z*budget),
              Fraction(index*upper[0]+(1000-index)*lower[0], 1000*z),
              Fraction(1000000*(upper[2]+lower[2]), z*budget*budget),
              Fraction(index*upper[1]+(1000-index)*lower[1], z*budget))
    return dict(zip(NAMES, map(pair, values)))


def schedule(rows):
    if len(rows) != 10:
        raise ValueError('Exactly ten root moments required')
    sums = {}
    for name in NAMES:
        values = [Fraction(int(row[name][0]), int(row[name][1])) for row in rows]
        if any(pair(value) != row[name] for value, row in zip(values, rows)):
            raise ValueError('Noncanonical moment')
        sums[name] = sum(values, Fraction()) / 10
    q, a, b, c, d = (sums[k] for k in NAMES)
    num, den = q*d-a*b, q*c-a*a
    if den < 0:
        raise ValueError('Negative variance')
    reason = 'zero_non_tie_mass' if q == 0 else 'zero_gap_variance' if den == 0 else None
    return {'moments': {k: pair(v) for k, v in sums.items()}, 'status': 'unavailable' if reason else 'defined',
            'reason': reason, 'numerator': pair(num), 'denominator': pair(den),
            'slope': None if reason else pair(num/den)}
