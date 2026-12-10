"""Independent integer-pair verification of fixed-schedule decompositions."""
from math import gcd


def _norm(n, d=1):
    if not d:
        raise ValueError('Zero denominator')
    if d < 0:
        n, d = -n, -d
    g = gcd(n, d)
    return (n // g, d // g)


def _add(x, y):
    return _norm(x[0] * y[1] + y[0] * x[1], x[1] * y[1])


def _sub(x, y):
    return _add(x, (-y[0], y[1]))


def _mul(x, y):
    return _norm(x[0] * y[0], x[1] * y[1])


def _div(x, y):
    return _norm(x[0] * y[1], x[1] * y[0])


def _read(x):
    if type(x) is not list or len(x) != 2 or any(type(s) is not str or not 0 < len(s) <= 100000 for s in x):
        raise ValueError('Invalid rational pair')
    try:
        p = _norm(int(x[0]), int(x[1]))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError('Invalid rational pair') from exc
    if [str(p[0]), str(p[1])] != x:
        raise ValueError('Noncanonical rational pair')
    return p


def _sum(xs):
    result = (0, 1)
    for x in xs:
        result = _add(result, x)
    return result


def _wire(x):
    return None if x is None else [str(x[0]), str(x[1])]


def _schedule(roots, slope):
    if type(roots) is not list or len(roots) != 10:
        raise ValueError('Exactly ten roots required')
    rows, zero = [], []
    for i, root in enumerate(roots):
        if type(root) is not dict or set(root) != set('qabcd'):
            raise ValueError('Invalid root')
        q, a, b, c, d = (_read(root[k]) for k in 'qabcd')
        if not (0 <= q[0] <= q[1] and b[0] >= 0 and _sub(q, b)[0] >= 0
                and min(a[0], c[0], d[0]) >= 0 and _sub(a, d)[0] >= 0):
            raise ValueError('Invalid moment bounds')
        if not q[0]:
            if any(x[0] for x in (a, b, c, d)):
                raise ValueError('Nonzero moment at zero mass')
            zero.append(i)
        else:
            rows.append((q, a, b, c, d))
    if not rows:
        raise ValueError('Zero non-tie mass')
    Q, A, B, C, D = (_sum(r[i] for r in rows) for i in range(5))
    cov = _div(_sub(_mul(Q, D), _mul(A, B)), _mul(Q, Q))
    var = _div(_sub(_mul(Q, C), _mul(A, A)), _mul(Q, Q))
    wc = _div(_sum(_sub(d, _div(_mul(a, b), q)) for q, a, b, c, d in rows), Q)
    wv = _div(_sum(_sub(c, _div(_mul(a, a), q)) for q, a, b, c, d in rows), Q)
    pair_cov, pair_var = [], []
    for i, (qi, ai, bi, _, _) in enumerate(rows):
        for qj, aj, bj, _, _ in rows[i + 1:]:
            dx = _sub(_div(ai, qi), _div(aj, qj))
            dy = _sub(_div(bi, qi), _div(bj, qj))
            weight = _mul(qi, qj)
            pair_cov.append(_mul(weight, _mul(dx, dy)))
            pair_var.append(_mul(weight, _mul(dx, dx)))
    bc = _div(_sum(pair_cov), _mul(Q, Q))
    bv = _div(_sum(pair_var), _mul(Q, Q))
    if (var[0] <= 0 or wv[0] < 0 or bv[0] < 0 or
            _add(wc, bc) != cov or _add(wv, bv) != var):
        raise ValueError('Invalid or zero variance')
    if _div(cov, var) != _read(slope):
        raise ValueError('Upstream slope mismatch')
    values = dict(q=_div(Q, (10, 1)), highNeedReceivesAllProbability=_div(B, Q),
                  gapOverall=_div(A, Q), gapGivenY1=_div(D, B) if B[0] else None,
                  gapGivenY0=_div(_sub(A, D), _sub(Q, B)) if Q != B else None,
                  covTotal=cov, covWithin=wc, covBetween=bc,
                  varTotal=var, varWithin=wv, varBetween=bv,
                  slope=_div(cov, var), slopeWithin=_div(wc, var), slopeBetween=_div(bc, var))
    return {'zero_weight_roots': zero, 'fields': {k: _wire(v) for k, v in values.items()}}


def verify_schedule(roots, slope, result):
    if _schedule(roots, slope) != result:
        raise ValueError('Schedule decomposition mismatch')
    return True


def verify_nine(schedules, result):
    if type(schedules) is not list or len(schedules) != 9:
        raise ValueError('Exactly nine schedules required')
    rows = []
    for item in schedules:
        if type(item) is not dict or set(item) != {'roots', 'slope'}:
            raise ValueError('Expected roots and slope')
        rows.append(_schedule(item['roots'], item['slope']))
    means = {}
    for k in rows[0]['fields']:
        values = [r['fields'][k] for r in rows]
        means[k] = None if any(v is None for v in values) else _wire(_div(_sum(map(_read, values)), (9, 1)))
    if result != {'schedules': rows, 'mean_fields': means}:
        raise ValueError('Nine-schedule decomposition mismatch')
    return True
