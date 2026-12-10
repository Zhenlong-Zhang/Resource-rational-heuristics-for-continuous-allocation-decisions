"""Exact non-tie covariance decomposition for fixed allocation schedules.

The caller must validate root identities, full allocation and scientific scope.
"""
from fractions import Fraction

from .high_price_population import NAMES, pair, rational


def _rational(value):
    try:
        return rational(value)
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError('Invalid rational pair') from exc


def decompose_schedule(roots, slope):
    if type(roots) is not list or len(roots) != 10:
        raise ValueError('Exactly ten root moments required')
    rows = []
    zero = []
    for i, root in enumerate(roots):
        if type(root) is not dict or set(root) != set(NAMES):
            raise ValueError('Expected five root moments')
        q, a, b, c, d = (_rational(root[k]) for k in NAMES)
        if not (0 <= q <= 1 and 0 <= b <= q and min(a, c, d) >= 0 and d <= a):
            raise ValueError('Invalid root moments')
        if not q:
            if any((a, b, c, d)):
                raise ValueError('Nonzero moment at zero mass')
            zero.append(i)
        else:
            rows.append((q, a, b, c, d))
    if not rows:
        raise ValueError('Zero non-tie mass')
    Q, A, B, C, D = (sum((r[i] for r in rows), Fraction()) for i in range(5))
    mx, my = A / Q, B / Q
    cov, var = D / Q - mx * my, C / Q - mx * mx
    wc = sum((d - a * b / q for q, a, b, c, d in rows), Fraction()) / Q
    wv = sum((c - a * a / q for q, a, b, c, d in rows), Fraction()) / Q
    bc = sum((q * (a / q - mx) * (b / q - my) for q, a, b, c, d in rows), Fraction()) / Q
    bv = sum((q * (a / q - mx) ** 2 for q, a, b, c, d in rows), Fraction()) / Q
    if var <= 0 or wv < 0 or bv < 0 or wc + bc != cov or wv + bv != var:
        raise ValueError('Invalid or zero variance decomposition')
    if _rational(slope) != cov / var:
        raise ValueError('Upstream slope mismatch')
    values = dict(q=Q / 10, highNeedReceivesAllProbability=my, gapOverall=mx,
                  gapGivenY1=D / B if B else None,
                  gapGivenY0=(A - D) / (Q - B) if Q != B else None,
                  covTotal=cov, covWithin=wc, covBetween=bc,
                  varTotal=var, varWithin=wv, varBetween=bv,
                  slope=cov / var, slopeWithin=wc / var, slopeBetween=bc / var)
    return {'zero_weight_roots': zero,
            'fields': {k: None if v is None else pair(v) for k, v in values.items()}}


def decompose_nine(schedules):
    if type(schedules) is not list or len(schedules) != 9:
        raise ValueError('Exactly nine schedules required')
    results = []
    for item in schedules:
        if type(item) is not dict or set(item) != {'roots', 'slope'}:
            raise ValueError('Expected roots and slope')
        results.append(decompose_schedule(item['roots'], item['slope']))
    means = {}
    for k in results[0]['fields']:
        values = [r['fields'][k] for r in results]
        means[k] = None if any(v is None for v in values) else pair(sum(map(_rational, values), Fraction()) / 9)
    return {'schedules': results, 'mean_fields': means}
