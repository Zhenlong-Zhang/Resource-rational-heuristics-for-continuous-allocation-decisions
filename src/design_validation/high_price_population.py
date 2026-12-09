"""Exact fixed-action population projection under a finite 53-bit law."""
from fractions import Fraction
import math

GRID = 1 << 53
NAMES = ('q', 'a', 'b', 'c', 'd')


def pair(value):
    q = Fraction(value)
    result = [str(q.numerator), str(q.denominator)]
    if max(map(len, result)) > 100000:
        raise ValueError('Exact output exceeds bounded integer schema')
    return result


def rational(value):
    if type(value) is not list or len(value) != 2 or any(type(x) is not str or not 0 < len(x) <= 100000 for x in value):
        raise ValueError('Expected bounded rational strings')
    q = Fraction(int(value[0]), int(value[1]))
    if pair(q) != value:
        raise ValueError('Expected reduced rational')
    return q


def cdf_counts(values):
    if type(values) is not list or len(values) != 100:
        raise ValueError('Expected all 100 binary64 CDF values')
    cdf = []
    for text in values:
        x = float.fromhex(text)
        if not math.isfinite(x) or x < 0 or x.hex() != text:
            raise ValueError('Noncanonical nonnegative CDF')
        cdf.append(Fraction.from_float(x))
    if any(a > b for a, b in zip(cdf, cdf[1:])):
        raise ValueError('Decreasing CDF')
    edges = [0]
    for value in cdf[:99]:
        scaled = value * GRID
        edges.append(max(0, min(GRID, -((-scaled.numerator) // scaled.denominator))))
    edges.append(GRID)
    counts = [b-a for a, b in zip(edges, edges[1:])]
    if any(n < 0 for n in counts) or sum(counts) != GRID:
        raise ValueError('Invalid finite-law partition')
    return counts


def root_moments(a, b, budget, first, index):
    if (type(budget) is not int or budget <= 0 or first not in ('A', 'B') or
            type(index) is not int or not 0 <= index <= 1000 or
            any(len(x) != 100 or any(type(n) is not int or n < 0 for n in x) or sum(x) != GRID for x in (a, b))):
        raise ValueError('Invalid fixed root')
    sums = [0] * 5
    for need_a, mass_a in enumerate(a, 1):
        for need_b, mass_b in enumerate(b, 1):
            if need_a == need_b or not mass_a or not mass_b:
                continue
            weight, gap = mass_a * mass_b, abs(need_a-need_b)
            higher_first = (need_a > need_b and first == 'A') or (need_b > need_a and first == 'B')
            share = index if higher_first else 1000-index
            for i, term in enumerate((1, gap, share, gap*gap, gap*share)):
                sums[i] += weight * term
    z = GRID * GRID
    values = (Fraction(sums[0], z), Fraction(1000*sums[1], z*budget),
              Fraction(sums[2], 1000*z), Fraction(1000000*sums[3], z*budget*budget),
              Fraction(sums[4], z*budget))
    return dict(zip(NAMES, map(pair, values)))


def schedule(rows):
    if len(rows) != 10:
        raise ValueError('Exactly ten roots must be mixed')
    moments = {name: sum((rational(row[name]) for row in rows), Fraction()) / 10 for name in NAMES}
    q, a, b, c, d = (moments[name] for name in NAMES)
    num, den = q*d-a*b, q*c-a*a
    if den < 0:
        raise ValueError('Negative variance')
    reason = 'zero_non_tie_mass' if q == 0 else 'zero_gap_variance' if den == 0 else None
    return {'moments': {k: pair(v) for k, v in moments.items()},
            'status': 'unavailable' if reason else 'defined', 'reason': reason,
            'numerator': pair(num), 'denominator': pair(den),
            'slope': None if reason else pair(num/den)}
