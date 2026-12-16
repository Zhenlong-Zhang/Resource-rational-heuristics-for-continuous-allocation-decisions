"""Independent integer reconstruction of repeated-report side factors."""


def reconstruct(prior, channel, reports, count, render, first=None, bits=160):
    reports = tuple(reports)
    if (type(bits) is not int or bits <= 0 or count not in (1, 2) or not reports or
            len(set(reports)) != len(reports) or set(prior) != set(channel) or
            (count == 1 and first is not None) or (count == 2 and first not in reports)):
        raise ValueError('Invalid reader support')
    denominator, rows, unknown = 1 << bits, {}, [0, 0]
    def check(pair):
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2 or
                any(type(x) is not int for x in pair) or not 0 <= pair[0] <= pair[1] <= denominator):
            raise ValueError('Invalid reader probability')
    for latent, prior_pair in prior.items():
        check(prior_pair)
        if set(channel[latent]) != set(reports):
            raise ValueError('Incomplete reader channel')
        for pair in channel[latent].values():
            check(pair)
        for y in (reports if count == 1 else (first,)):
            for z in ((None,) if count == 1 else reports):
                history = (y,) if z is None else (y, z)
                display = render(history)
                if display is not None and not isinstance(display, str):
                    raise ValueError('Invalid reader display')
                lo, hi = prior_pair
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


def check(producer, independent):
    if producer != independent:
        raise ValueError('Independent side reconstruction differs')
    return {'status': 'PASS', 'scope': 'directed local factors only'}
