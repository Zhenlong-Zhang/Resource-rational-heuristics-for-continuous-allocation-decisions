"""Saved nine-schedule fit diagnostics; no fitting, sampling or source authentication.

``calculate(fits, replicate_ids=range(2, 1841))`` requires a complete roster.
Pass an explicit smaller contiguous roster for software tests or new inputs.
All intervals are deterministic quantization bounds, not confidence intervals.
The iid components are conditional candidates, not established population facts.
"""
from fractions import Fraction
from math import gcd, isqrt

Q = 10**24


def _matrix(fits, replicate_ids):
    ids = list(replicate_ids)
    if len(ids) < 2 or any(type(x) is not int for x in ids) or ids != list(range(ids[0], ids[-1] + 1)):
        raise ValueError('replicate IDs must be a contiguous roster of at least two integers')
    wanted = {(r, v) for r in ids for v in range(9)}
    found = {}
    for fit in fits:
        r, v = fit.get('replicateId'), fit.get('variant')
        if type(r) is not int or type(v) is not int or (r, v) not in wanted or (r, v) in found:
            raise ValueError('unexpected or duplicate fit identity')
        slope = fit.get('slope')
        if fit.get('status') != 'defined' or not isinstance(slope, list) or len(slope) != 2:
            raise ValueError('all fits must be defined rational pairs')
        eligible, ties = fit.get('eligibleMains'), fit.get('tieMains')
        if ('reason' not in fit or fit['reason'] is not None or fit.get('displayReplicateIndex') != r-1 or
                type(eligible) is not list or type(ties) is not list or len(eligible) < 2 or
                any(type(x) is not int for x in eligible + ties) or len(eligible + ties) != 10 or
                set(eligible + ties) != set(range(1, 11))):
            raise ValueError('Invalid defined-fit root partition')
        if any(type(x) is not str or len(x) > 100 for x in slope):
            raise ValueError('invalid rational encoding')
        try:
            a, b = map(int, slope)
        except ValueError as exc:
            raise ValueError('invalid rational encoding') from exc
        if [str(a), str(b)] != slope or b <= 0 or gcd(a, b) != 1:
            raise ValueError('rational must be canonical and reduced')
        found[r, v] = Q * a // b
    if found.keys() != wanted:
        raise ValueError('incomplete nine-schedule roster')
    return [[found[r, v] for v in range(9)] for r in ids]


def _pair(value):
    return [str(value.numerator), str(value.denominator)]


def _interval(point, error, unit):
    lo, hi = point - error, point + error
    available = hi - lo <= Fraction(1, 10**8)
    result = {'estimate': _pair(point), 'lower': _pair(lo), 'upper': _pair(hi),
              'width': _pair(hi - lo), 'unit': unit,
              'precisionStatus': 'available' if available else 'precision_unresolved'}
    for places in (6, 9):
        a, b = _round_half_even(lo, places), _round_half_even(hi, places)
        result['display%d' % places] = a if available and a == b else None
        result['display%dStatus' % places] = 'available' if available and a == b else 'rounding_unresolved'
    return result


def _round_half_even(value, places):
    scale = 10**places
    n, rem = divmod(abs(value.numerator) * scale, value.denominator)
    n += 2*rem > value.denominator or (2*rem == value.denominator and n % 2 == 1)
    sign = '-' if value < 0 and n else ''
    return sign + str(n // scale) + '.' + str(n % scale).zfill(places)


def _sqrt_round(value, places):
    scale = 10**places
    target = value.numerator * scale * scale
    below = isqrt(target // value.denominator)
    if 4 * target > (2 * below + 1)**2 * value.denominator or (4 * target == (2 * below + 1)**2 * value.denominator and below % 2):
        below += 1
    whole, remainder = divmod(below, scale)
    return str(whole) + '.' + str(remainder).zfill(places)


def _sqrt_interval(low, high):
    if high < 0 or low > high:
        raise ValueError('Invalid nonnegative variance interval')
    low = max(Fraction(), low)
    scale = 10**12
    a = isqrt(low.numerator * scale * scale // low.denominator)
    b = isqrt(high.numerator * scale * scale // high.denominator)
    if b*b*high.denominator != high.numerator*scale*scale:
        b += 1
    def text(x):
        return str(x // scale) + '.' + str(x % scale).zfill(12)
    ok = Fraction(b-a, scale) <= Fraction(1, 10**8)
    result = {'lowerGrid12': text(a), 'upperGrid12': text(b),
              'precisionStatus': 'available' if ok else 'precision_unresolved', 'unit': 'slope'}
    for places in (6, 9):
        lo, hi = _sqrt_round(low, places), _sqrt_round(high, places)
        result['display%d' % places] = lo if ok and lo == hi else None
        result['display%dStatus' % places] = 'available' if ok and lo == hi else 'rounding_unresolved'
    return result


def calculate(fits, replicate_ids=range(2, 1841)):
    replicate_ids = list(replicate_ids)
    matrix = _matrix(fits, replicate_ids)
    n, k = len(matrix), 9
    columns = [sum(row[i] for row in matrix) for i in range(k)]
    products = [[sum(row[i] * row[j] for row in matrix) for j in range(k)] for i in range(k)]
    row_squares = sum(sum(row)**2 for row in matrix)
    grand = sum(columns)
    scale = Q * Q
    mean_s2 = Fraction(k * sum(products[i][i] for i in range(k)) - row_squares, k * (k-1) * n * scale)
    between = Fraction(k * sum(x*x for x in columns) - grand*grand, k * (k-1) * n*n * scale)
    within = mean_s2 - between
    iid_within = Fraction(n, n-1) * within
    iid_between = between - within / (n-1)
    variance_m = Fraction(n*row_squares-grand*grand, n*(n-1)*k*k*scale)
    mean_m = Fraction(grand, n*k*Q)
    maximum = max(abs(x) for row in matrix for x in row)
    e = Fraction(4*maximum+2, scale)
    cov_error = Fraction(2*n, n-1)*e
    points = {'meanS2': (mean_s2, e), 'betweenSample': (between, e),
              'withinSample': (within, 2*e), 'withinIID': (iid_within, cov_error),
              'betweenIID': (iid_between, e + 2*e/(n-1)),
              'varianceM': (variance_m, cov_error), 'meanM': (mean_m, Fraction(1, Q))}
    covariance = [[_interval(Fraction(n*products[i][j]-columns[i]*columns[j], n*(n-1)*scale),
                             cov_error, 'slope^2') for j in range(k)] for i in range(k)]
    return {'n': n, 'k': k, 'q': str(Q), 'replicateIds': list(replicate_ids),
            'population': 'all_nine_fits_defined', 'maxAbsInteger': str(maximum),
            'arithmeticErrorBoundE': _pair(e),
            'components': {name: _interval(x, err, 'slope' if name == 'meanM' else 'slope^2')
                           for name, (x, err) in points.items()}, 'covariance': covariance,
            'sdM': _sqrt_interval(variance_m - cov_error, variance_m + cov_error)}
