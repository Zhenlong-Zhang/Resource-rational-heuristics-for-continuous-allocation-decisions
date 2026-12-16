"""Exact Figure 4 fold arithmetic; callers authenticate each row's price, epoch and source."""
from fractions import Fraction


def _pair(value):
    if type(value) is not list or len(value) != 2 or any(type(x) is not str for x in value):
        raise ValueError('expected canonical rational pair')
    try:
        x = Fraction(int(value[0]), int(value[1]))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError('invalid rational pair') from exc
    if [str(x.numerator), str(x.denominator)] != value or not 0 <= x <= 1:
        raise ValueError('noncanonical or out of range share')
    return x


def compute_fold(rows, variant, block, price, replicates=None):
    if type(variant) is not int or not 0 <= variant < 9 or type(block) is not int or not 0 <= block < 183:
        raise ValueError('invalid fold identity')
    if price not in ('rho_0', 'rho_0.00001', 'rho_0.0001', 'rho_0.001', 'rho_geometric_0.001_0.01', 'rho_0.01') or type(rows) is not list or len(rows) != 100:
        raise ValueError('invalid price or roster size')
    start = 2 + 10 * block
    reps = list(range(start, start + 10)) if replicates is None else replicates
    if type(reps) is not list or len(reps) != 10 or any(type(r) is not int or r < 1 for r in reps) or len(set(reps)) != 10:
        raise ValueError('expected ten unique positive replicate IDs')
    expected = {(r, variant, m) for r in reps for m in range(1, 11)}
    seen, ties, points = set(), [], []
    for row in rows:
        try:
            key = (row['replicateId'], row['variant'], row['main'])
            needs, budget = row['latentDisplayed'], row['initialBudget']
            share = row['higherNeedShare']
            if any(type(x) is not int for x in key) or key not in expected or key in seen:
                raise ValueError('invalid or duplicate identity')
            seen.add(key)
            if type(needs) is not list or len(needs) != 2 or any(type(x) is not int or not 1 <= x <= 100 for x in needs) or type(budget) is not int or budget <= 0:
                raise ValueError('invalid needs or budget')
            non_tie = needs[0] != needs[1]
            if type(row['nonTie']) is not bool or row['nonTie'] != non_tie or row['status'] != ('complete' if non_tie else 'exact_tie') or row['reason'] != (None if non_tie else 'equal_true_needs'):
                raise ValueError('invalid tie metadata')
            if not non_tie:
                ties.append([key[0], key[2]])
                continue
            x = Fraction(1000 * abs(needs[0] - needs[1]), budget)
            y = _pair(share)
            points.append((x, y))
        except (KeyError, TypeError) as exc:
            raise ValueError('invalid endpoint row') from exc
    n = len(points)
    sx = sum((x for x, y in points), Fraction())
    sy = sum((y for x, y in points), Fraction())
    den = n * sum((x*x for x, y in points), Fraction()) - sx*sx
    num = n * sum((x*y for x, y in points), Fraction()) - sx*sy
    reason = 'fewer_than_two_non_ties' if n < 2 else ('constant_non_tie_gap' if not den else None)
    slope = None if reason else num / den
    return {'variant': variant, 'block': block, 'price': price, 'replicateIds': sorted(reps), 'nBeforeTies': 100,
            'nAfterTies': n, 'tieIDs': sorted(ties), 'defined': slope is not None,
            'reason': reason, 'rank': 2 if slope is not None else (1 if n else 0),
            'slope': None if slope is None else [str(slope.numerator), str(slope.denominator)]}


def reduce_schedules(folds):
    """Equal-weight nine schedules only when every slope is defined."""
    if type(folds) is not list or len(folds) != 9 or {f['variant'] for f in folds} != set(range(9)):
        raise ValueError('expected nine distinct schedules')
    if len({(f['block'], f['price']) for f in folds}) != 1:
        raise ValueError('mixed fold identities')
    rosters = [f['replicateIds'] for f in folds]
    if any(type(r) is not list or len(r) != 10 or any(type(x) is not int or x < 1 for x in r)
           or r != sorted(set(r)) for r in rosters) or any(r != rosters[0] for r in rosters[1:]):
        raise ValueError('mixed or invalid replicate rosters')
    missing = sorted(f['variant'] for f in folds if not f['defined'])
    if missing:
        return {'defined': False, 'undefinedVariants': missing, 'meanSlope': None, 'sampleVariance': None}
    values = [Fraction(int(f['slope'][0]), int(f['slope'][1])) for f in folds]
    mean = sum(values, Fraction()) / 9
    variance = sum(((v - mean) ** 2 for v in values), Fraction()) / 8
    return {'defined': True, 'undefinedVariants': [], 'meanSlope': [str(mean.numerator), str(mean.denominator)],
            'sampleVariance': [str(variance.numerator), str(variance.denominator)]}
