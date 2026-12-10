"""Independent pair-difference reader for complete saved nine-fit vectors."""
from fractions import Fraction
from math import gcd

SCALE = 10**24


def _floor_sqrt(value):
    if value < 0:
        raise ValueError('Negative square-root argument')
    lo, hi = 0, 1 << ((value.bit_length() + 1) // 2 + 1)
    while lo + 1 < hi:
        middle = (lo + hi) // 2
        if middle * middle <= value:
            lo = middle
        else:
            hi = middle
    return lo


def verify(fits, result, replicate_ids=range(2, 1841)):
    ids = list(replicate_ids)
    if len(ids) < 2 or any(type(r) is not int for r in ids) or ids != list(range(ids[0], ids[-1]+1)):
        raise ValueError('invalid replicate roster')
    values = {}
    for row in fits:
        r, v = row.get('replicateId'), row.get('variant')
        if type(r) is not int or type(v) is not int or r not in ids or not 0 <= v < 9 or (r, v) in values:
            raise ValueError('duplicate or unexpected fit')
        pair = row.get('slope')
        if row.get('status') != 'defined' or not isinstance(pair, list) or len(pair) != 2 or any(type(x) is not str or len(x) > 100 for x in pair):
            raise ValueError('undefined or invalid slope')
        eligible, ties = row.get('eligibleMains'), row.get('tieMains')
        if ('reason' not in row or row['reason'] is not None or row.get('displayReplicateIndex') != r-1 or
                type(eligible) is not list or type(ties) is not list or len(eligible) < 2 or
                any(type(x) is not int for x in eligible + ties) or len(eligible + ties) != 10 or
                set(eligible + ties) != set(range(1, 11))):
            raise ValueError('Invalid defined-fit root partition')
        try:
            a, b = (int(x) for x in pair)
        except ValueError as exc:
            raise ValueError('invalid slope') from exc
        if [str(a), str(b)] != pair or b <= 0 or gcd(a, b) != 1:
            raise ValueError('noncanonical slope')
        quotient, rem = divmod(abs(a)*SCALE, b)
        values[r, v] = quotient if a >= 0 else -quotient - bool(rem)
    if len(values) != len(ids)*9:
        raise ValueError('missing fit')
    n = len(ids)
    rows = [[values[r, v] for v in range(9)] for r in ids]
    diffs = [[row[i]-row[j] for row in rows] for i in range(9) for j in range(i+1, 9)]
    ms = Fraction(sum(x*x for d in diffs for x in d), 72*n*SCALE**2)
    between = Fraction(sum(sum(d)**2 for d in diffs), 72*n*n*SCALE**2)
    within = ms-between
    totals = [sum(row) for row in rows]
    grand = sum(totals)
    expected = {'meanS2': ms, 'betweenSample': between, 'withinSample': within,
                'withinIID': n*within/(n-1), 'betweenIID': between-within/(n-1),
                'varianceM': Fraction(n*sum(x*x for x in totals)-grand*grand, n*(n-1)*81*SCALE**2),
                'meanM': Fraction(grand, n*9*SCALE)}
    maximum = max(abs(x) for row in rows for x in row)
    e = Fraction(4*maximum+2, SCALE**2)
    ce = Fraction(2*n, n-1)*e
    errors = {'meanS2': e, 'betweenSample': e, 'withinSample': 2*e,
              'withinIID': ce, 'betweenIID': e+2*e/(n-1), 'varianceM': ce, 'meanM': Fraction(1, SCALE)}
    def check(interval, point, error, unit):
        def pair(x): return [str(x.numerator), str(x.denominator)]
        available = 2*error <= Fraction(1, 10**8)
        expected_interval = {'estimate': pair(point), 'lower': pair(point-error), 'upper': pair(point+error),
                             'width': pair(2*error), 'unit': unit,
                             'precisionStatus': 'available' if available else 'precision_unresolved'}
        def rounded(value, places):
            scale = 10**places
            floor, rem = divmod(abs(value.numerator)*scale, value.denominator)
            comparison = 2*rem-value.denominator
            floor += comparison > 0 or (comparison == 0 and floor % 2 == 1)
            return ('-' if value < 0 and floor else '') + str(floor // scale) + '.' + str(floor % scale).zfill(places)
        for places in (6, 9):
            a, b = rounded(point-error, places), rounded(point+error, places)
            expected_interval['display%d' % places] = a if available and a == b else None
            expected_interval['display%dStatus' % places] = 'available' if available and a == b else 'rounding_unresolved'
        return interval == expected_interval
    if (result.get('n') != n or result.get('k') != 9 or result.get('q') != str(SCALE)
            or result.get('replicateIds') != ids or result.get('population') != 'all_nine_fits_defined'
            or result.get('maxAbsInteger') != str(maximum)
            or result.get('arithmeticErrorBoundE') != [str(e.numerator), str(e.denominator)]):
        raise ValueError('roster or arithmetic identity mismatch')
    components = result.get('components', {})
    if set(components) != set(expected) or any(not check(components[name], x, errors[name], 'slope' if name == 'meanM' else 'slope^2') for name, x in expected.items()):
        raise ValueError('component mismatch')
    cov = result.get('covariance')
    if not isinstance(cov, list) or len(cov) != 9 or any(not isinstance(x, list) or len(x) != 9 for x in cov):
        raise ValueError('covariance shape mismatch')
    for i in range(9):
        for j in range(9):
            # Pair differences reconstruct cross-products without using the producer matrix.
            si = sum(row[i] for row in rows); sj = sum(row[j] for row in rows)
            cross = sum((row[i]**2 + row[j]**2 - (row[i]-row[j])**2)//2 for row in rows)
            point = Fraction(n*cross-si*sj, n*(n-1)*SCALE**2)
            if not check(cov[i][j], point, ce, 'slope^2'):
                raise ValueError('covariance mismatch')
    low, high = max(Fraction(), expected['varianceM']-ce), expected['varianceM']+ce
    if high < 0:
        raise ValueError('Invalid variance interval')
    scale = 10**12
    lower = _floor_sqrt(low.numerator * scale**2 // low.denominator)
    upper = _floor_sqrt(high.numerator * scale**2 // high.denominator)
    if upper**2 * high.denominator < high.numerator * scale**2:
        upper += 1
    def grid_text(x):
        return f'{x // scale}.{x % scale:012d}'
    available = Fraction(upper-lower, scale) <= Fraction(1, 10**8)
    expected_sd = {'lowerGrid12': grid_text(lower), 'upperGrid12': grid_text(upper),
                   'precisionStatus': 'available' if available else 'precision_unresolved', 'unit': 'slope'}
    def rounded(value, places):
        s = 10**places
        x = _floor_sqrt(value.numerator*s*s // value.denominator)
        comparison = 4*value.numerator*s*s - (2*x+1)**2*value.denominator
        x += comparison > 0 or (comparison == 0 and x % 2 == 1)
        return str(x // s) + '.' + str(x % s).zfill(places)
    for places in (6, 9):
        a, b = rounded(low, places), rounded(high, places)
        expected_sd['display%d' % places] = a if available and a == b else None
        expected_sd['display%dStatus' % places] = 'available' if available and a == b else 'rounding_unresolved'
    if result.get('sdM') != expected_sd:
        raise ValueError('Mean standard-deviation enclosure differs')
    return True
