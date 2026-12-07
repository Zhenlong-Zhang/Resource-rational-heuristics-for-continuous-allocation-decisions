"""Independent pair-difference reader for repeated high-price OLS."""
from collections import Counter
from fractions import Fraction


def saved_points(rows, roots, replicate, variant):
    """Independently admit the ordered supplied scientific endpoint records."""
    if type(rows) is not list or len(rows) != 10:
        raise ValueError('Expected ten endpoints')
    points = []
    for index, row in enumerate(rows):
        main = index + 1
        root = roots[10*variant + index]
        endpoint = row['endpoint']
        key = ['C5', variant, main]
        logical = endpoint['latentLogical']
        budget = root['config']['task']['total_millihours']
        if (root['rootKey'] != key or row['rootKey'] != key or endpoint['rootKey'] != key or
                type(row['replicateId']) is not int or row['replicateId'] != replicate or
                type(row['ordinal']) is not int or row['ordinal'] != 90*(replicate-1)+10*variant+index or
                type(logical) is not dict or set(logical) != {'A', 'B'} or
                any(type(x) is not int or not 1 <= x <= 100 for x in logical.values())):
            raise ValueError('Reference identity or latent needs differ')
        first, second = (logical[k] for k in root['logicalToDisplayed'])
        tie = first == second
        if (endpoint['latentDisplayed'] != [first, second] or type(endpoint['initialBudget']) is not int or
                endpoint['initialBudget'] != budget or type(endpoint['remainingBudget']) is not int or
                not 0 < endpoint['remainingBudget'] <= budget or type(endpoint['queryCount']) is not int or
                endpoint['queryCount'] < 0 or endpoint['nonTie'] is not (not tie) or
                endpoint['status'] != ('exact_tie' if tie else 'complete') or
                endpoint['reason'] != ('equal_true_needs' if tie else None)):
            raise ValueError('Reference endpoint admission failed')
        share = endpoint['higherNeedShare']
        if tie:
            if share is not None:
                raise ValueError('Tie share is undefined')
        else:
            value = Fraction(int(share[0]), int(share[1]))
            if _encode(value) != share or not 0 <= value <= 1:
                raise ValueError('Invalid retained share')
        points.append((first, second, budget))
    return points


def _encode(x):
    return [str(x.numerator), str(x.denominator)]


def fit(replicate, variant, points):
    if len(points) != 10:
        raise ValueError('Expected ten original roots')
    xs, eligible, ties = [], [], []
    for main, (first, second, budget) in enumerate(points, 1):
        if (any(type(x) is not int for x in (first, second, budget)) or
                not 1 <= first <= 100 or not 1 <= second <= 100 or budget <= 0):
            raise ValueError('Invalid endpoint')
        if first == second:
            ties.append(main)
        else:
            eligible.append(main)
            xs.append((Fraction(1000 * abs(first-second), budget), Fraction(int(first > second))))
    numerator = sum(((a-c)*(b-d) for i, (a, b) in enumerate(xs) for c, d in xs[:i]), Fraction())
    denominator = sum(((a-c)**2 for i, (a, _) in enumerate(xs) for c, _ in xs[:i]), Fraction())
    reason = ('fewer_than_two_non_ties' if len(xs) < 2 else
              'constant_non_tie_gap' if denominator == 0 else None)
    return {'replicateId': replicate, 'displayReplicateIndex': replicate-1,
            'variant': variant, 'status': 'undefined' if reason else 'defined',
            'reason': reason, 'eligibleMains': eligible, 'tieMains': ties,
            'numerator': _encode(numerator), 'denominator': _encode(denominator),
            'slope': None if reason else _encode(numerator/denominator)}


def check_summary(fits, summary, replicates):
    wanted = [(rep, v) for rep in sorted(replicates) for v in range(9)]
    if [(f['replicateId'], f['variant']) for f in fits] != wanted:
        raise ValueError('Incorrect reference fit roster')
    means, squares, undefined_variants = [], [], []
    for offset in range(0, len(fits), 9):
        nine = fits[offset:offset+9]
        undefined_variants.append([x['variant'] for x in nine if x['status'] == 'undefined'])
        slopes = [Fraction(int(x['slope'][0]), int(x['slope'][1])) for x in nine if x['slope'] is not None]
        if len(slopes) != 9:
            means.append(None)
            squares.append(None)
            continue
        means.append(sum(slopes, Fraction()) / 9)
        squares.append(sum(((x-y)**2 for i, x in enumerate(slopes) for y in slopes[:i]), Fraction()) / 72)
    for key, values in (('cdfM', means), ('cdfS', squares)):
        observed = summary[key]
        counts = Counter(value for value in values if value is not None)
        undefined = len(values) - sum(counts.values())
        if observed['denominator'] != len(values) or observed['undefined'] != undefined:
            raise ValueError('CDF denominator or undefined count differs')
        cumulative = undefined
        expected = [({'kind': 'undefined_negative_infinity'}, undefined, undefined)]
        for value, count in sorted(counts.items()):
            cumulative += count
            label = ({'kind': 'nonnegative_square_root', 'radicand': _encode(value)} if key == 'cdfS'
                     else {'kind': 'rational', 'value': _encode(value)})
            expected.append((label, count, cumulative))
        actual = [(x['value'], x['count'], x['cumulative']) for x in observed['steps']]
        if actual != expected:
            raise ValueError('Independent CDF check failed')
    for index, (mean, variance) in enumerate(zip(means, squares)):
        row = summary['repetitions'][index]
        expected_s = None if variance is None else {'kind': 'nonnegative_square_root', 'radicand': _encode(variance)}
        if (row['replicateId'] != sorted(replicates)[index] or row['displayReplicateIndex'] != sorted(replicates)[index]-1
                or row['status'] != ('undefined' if mean is None else 'defined')
                or row['undefinedVariants'] != undefined_variants[index]
                or row['M'] != (None if mean is None else _encode(mean))
                or row['S2'] != (None if variance is None else _encode(variance)) or row['S'] != expected_s):
            raise ValueError('Independent mean or sample variance differs')
