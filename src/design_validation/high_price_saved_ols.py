"""Exact ten-root OLS for the high-price first-displayed-recipient rule.

This saved-outcome estimand is distinct from the population projection. A
regenerated fixed-seed input is not automatically authenticated historical data.
"""
from collections import Counter
from fractions import Fraction


def pair(value):
    return [str(value.numerator), str(value.denominator)]


def _fraction(value):
    result = Fraction(int(value[0]), int(value[1]))
    if pair(result) != value:
        raise ValueError('Expected a canonical rational pair')
    return result


def fit(replicate, variant, points):
    """Compute a complete schedule fit by exact scalar normal equations."""
    if len(points) != 10:
        raise ValueError('A schedule requires exactly ten ordered roots')
    xs, ys, eligible, ties = [], [], [], []
    for main, (a, b, budget) in enumerate(points, 1):
        if (any(type(x) is not int for x in (a, b, budget)) or
                not 1 <= a <= 100 or not 1 <= b <= 100 or budget <= 0):
            raise ValueError('Expected two integer needs and positive initial budget')
        if a == b:
            ties.append(main)
        else:
            eligible.append(main)
            xs.append(Fraction(1000 * abs(a - b), budget))
            ys.append(Fraction(int(a > b)))
    n = len(xs)
    numerator = n * sum((x*y for x, y in zip(xs, ys)), Fraction()) - sum(xs, Fraction()) * sum(ys, Fraction())
    denominator = n * sum((x*x for x in xs), Fraction()) - sum(xs, Fraction())**2
    reason = ('fewer_than_two_non_ties' if n < 2 else
              'constant_non_tie_gap' if denominator == 0 else None)
    return {'replicateId': replicate, 'displayReplicateIndex': replicate-1,
            'variant': variant, 'status': 'undefined' if reason else 'defined',
            'reason': reason, 'eligibleMains': eligible, 'tieMains': ties,
            'numerator': pair(numerator), 'denominator': pair(denominator),
            'slope': None if reason else pair(numerator / denominator)}


def cdf(values, square_root=False):
    undefined = sum(value is None for value in values)
    counts = Counter(value for value in values if value is not None)
    cumulative = undefined
    steps = [{'value': {'kind': 'undefined_negative_infinity'}, 'count': undefined,
              'cumulative': undefined}]
    for value, count in sorted(counts.items()):
        cumulative += count
        label = ({'kind': 'nonnegative_square_root', 'radicand': pair(value)}
                 if square_root else {'kind': 'rational', 'value': pair(value)})
        steps.append({'value': label, 'count': count, 'cumulative': cumulative})
    return {'denominator': len(values), 'undefined': undefined,
            'validDenominator': len(values) - undefined, 'steps': steps,
            'secondaryValidOnly': {'description': 'Remove the distinguished undefined mass; descriptive only',
                                   'denominator': len(values) - undefined}}


def summarize(fits, replicates):
    wanted = [(rep, v) for rep in sorted(replicates) for v in range(9)]
    if [(x['replicateId'], x['variant']) for x in fits] != wanted:
        raise ValueError('Complete ordered fit roster required')
    rows, means, variances = [], [], []
    for i in range(0, len(fits), 9):
        nine = fits[i:i+9]
        bad = [x['variant'] for x in nine if x['status'] == 'undefined']
        slopes = [] if bad else [_fraction(x['slope']) for x in nine]
        mean = None if bad else sum(slopes, Fraction()) / 9
        variance = None if bad else sum(((x - mean)**2 for x in slopes), Fraction()) / 8
        means.append(mean)
        variances.append(variance)
        rows.append({'replicateId': nine[0]['replicateId'],
                     'displayReplicateIndex': nine[0]['replicateId']-1,
                     'status': 'undefined' if bad else 'defined', 'undefinedVariants': bad,
                     'M': None if bad else pair(mean), 'S2': None if bad else pair(variance),
                     'S': None if bad else {'kind': 'nonnegative_square_root', 'radicand': pair(variance)}})
    return {'fits': fits, 'repetitions': rows, 'cdfM': cdf(means), 'cdfS': cdf(variances, True),
            'interpretation': 'descriptive; input authority and inference assumptions are separate'}


def fixed_seed_points(roots, latent, replicate, variant):
    """Regenerate latent categories through the public fixed scientific law."""
    from . import c5_public_streams as streams
    if type(replicate) is not int or not 2 <= replicate <= 1840 or not 0 <= variant < 9:
        raise ValueError('Expected future repetition and fixed schedule')
    points = []
    for main in range(1, 11):
        root = roots[10 * variant + main - 1]
        if root['rootKey'] != ['C5', variant, main]:
            raise ValueError('Fixed root order changed')
        order = root['logicalToDisplayed']
        logical = {name: streams.private_draw(streams.private_key(variant, main, replicate, name, 'latent', 0), latent)['category']
                   for name in ('A', 'B')}
        points.append((logical[order[0]], logical[order[1]], root['config']['task']['total_millihours']))
    return points


def saved_points(rows, roots, replicate, variant):
    """Validate a complete supplied schedule against the fixed root definitions."""
    if type(rows) is not list or len(rows) != 10:
        raise ValueError('Expected ten supplied endpoint records')
    points = []
    for main, row in enumerate(rows, 1):
        key = ['C5', variant, main]
        root = roots[10 * variant + main - 1]
        e = row['endpoint']
        if (row['rootKey'] != key or root['rootKey'] != key or type(row['replicateId']) is not int or
                row['replicateId'] != replicate or type(row['ordinal']) is not int or
                row['ordinal'] != 90 * (replicate-1) + 10 * variant + main-1 or e['rootKey'] != key):
            raise ValueError('Endpoint identity or ordinal differs')
        logical = e['latentLogical']
        if (type(logical) is not dict or set(logical) != {'A', 'B'} or
                any(type(v) is not int or not 1 <= v <= 100 for v in logical.values())):
            raise ValueError('Invalid logical latent needs')
        displayed = [logical[k] for k in root['logicalToDisplayed']]
        budget = root['config']['task']['total_millihours']
        tie = displayed[0] == displayed[1]
        if (e['latentDisplayed'] != displayed or type(e['initialBudget']) is not int or e['initialBudget'] != budget or
                type(e['remainingBudget']) is not int or not 0 < e['remainingBudget'] <= budget or
                type(e['queryCount']) is not int or e['queryCount'] < 0 or
                e['nonTie'] is not (not tie) or e['status'] != ('exact_tie' if tie else 'complete') or
                e['reason'] != ('equal_true_needs' if tie else None)):
            raise ValueError('Endpoint attributes differ from fixed root')
        if tie:
            if e.get('higherNeedShare') is not None:
                raise ValueError('Tie cannot have a higher-need share')
        elif not 0 <= _fraction(e['higherNeedShare']) <= 1:
            raise ValueError('Invalid retained low-price share')
        points.append((displayed[0], displayed[1], budget))
    return points
