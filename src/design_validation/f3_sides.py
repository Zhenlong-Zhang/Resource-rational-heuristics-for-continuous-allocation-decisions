"""Directed recipient-local repeated-report factors for ideal F3."""
from fractions import Fraction


def side(prior, channel, reports, count, render, first=None, bits=160):
    """One report, or a disjoint two-report shard with a fixed first report."""
    reports = tuple(reports)
    if (type(bits) is not int or bits <= 0 or count not in (1, 2) or not reports or
            len(set(reports)) != len(reports) or set(prior) != set(channel) or
            (count == 2 and first not in reports) or (count == 1 and first is not None)):
        raise ValueError('Invalid side support or shard')
    denominator = 1 << bits
    def check(pair):
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2 or
                any(type(x) is not int for x in pair) or not 0 <= pair[0] <= pair[1] <= denominator):
            raise ValueError('Invalid dyadic probability')
    for latent, pair in prior.items():
        check(pair)
        if set(channel[latent]) != set(reports):
            raise ValueError('Incomplete report channel')
        for report in reports:
            check(channel[latent][report])
    histories = ((y,) for y in reports) if count == 1 else ((first, y) for y in reports)
    rows, unknown = {}, [0, 0]
    for history in histories:
        display = render(history)
        if display is not None and not isinstance(display, str):
            raise ValueError('Invalid display')
        for latent, (lo, hi) in prior.items():
            for report in history:
                a, b = channel[latent][report]
                lo, hi = lo * a, hi * b
            if display is None:
                unknown[0] += lo
                unknown[1] += hi
            else:
                values = rows.setdefault(display, {})
                a, b = values.get(latent, (0, 0))
                values[latent] = (a + lo, b + hi)
    return {'joint': rows, 'unknown': tuple(unknown),
            'denominatorExponent': bits * (count + 1), 'firstReport': first}


def unresolved_upper(two, one):
    def totals(value):
        denominator = 1 << value['denominatorExponent']
        unresolved = Fraction(value['unknown'][1], denominator)
        resolved = sum((Fraction(x[1], denominator) for row in value['joint'].values()
                        for x in row.values()), Fraction())
        return resolved, unresolved
    ar, au = totals(two)
    br, bu = totals(one)
    return min((ar + au) * (br + bu), au * (br + bu) + ar * bu)
