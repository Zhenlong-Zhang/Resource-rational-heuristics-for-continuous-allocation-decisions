"""Exact binomial and conservative interval tools for synthetic hypothesis analyses."""
from fractions import Fraction as F
from functools import lru_cache
from math import comb

class InvalidInput(ValueError):
    pass

def require(value, message):
    if not value:
        raise InvalidInput(message)


def encoded(q):
    q = F(q)
    return {'numerator': q.numerator, 'denominator': q.denominator, 'display': float(q)}


def bracket(lo, hi):
    require(F(0) <= lo <= hi <= F(1), 'invalid probability bracket')
    return {'lower': encoded(lo), 'upper': encoded(hi), 'exact': lo == hi}


def decoded(value):
    return F(value['numerator'], value['denominator'])


def interval(value):
    return decoded(value['lower']), decoded(value['upper'])


def counts(x, n):
    require(type(x) is int and type(n) is int and 0 <= x <= n, 'invalid integer counts')


@lru_cache(maxsize=4096)
def binomial_tail(x, n, p):
    """Exact P(X>=x), including the support boundaries; no normal approximation."""
    counts(x, n)
    p = F(p)
    require(0 <= p <= 1, 'probability outside [0,1]')
    a, b = p.numerator, p.denominator
    return F(sum(comb(n, k) * a**k * (b-a)**(n-k) for k in range(x, n+1)), b**n)


@lru_cache(maxsize=4096)
def cp_lower(x, n, error, bits=42):
    """Certified bracket for one-sided CP lower bound, via exact binomial tail.

    Tail at lower endpoint <= error <= tail at upper endpoint. The root is
    unique for 0<x<=n, 0<error<1. Grid precision changes only certification width.
    """
    counts(x, n)
    error = F(error)
    require(n > 0 and 0 < error < 1 and type(bits) is int and bits >= 1, 'invalid CP domain')
    if x == 0:
        return F(0), F(0)
    lo, hi = F(0), F(1)
    for _ in range(bits):
        mid = (lo+hi)/2
        tail = binomial_tail(x, n, mid)
        if tail == error:
            return mid, mid
        if tail < error:
            lo = mid
        else:
            hi = mid
    return lo, hi


def cp_upper(x, n, error, bits=42):
    lo, hi = cp_lower(n-x, n, error, bits)
    return 1-hi, 1-lo


def cp_interval(x, n):
    counts(x, n)
    if n == 0:
        return None
    lo = cp_lower(x, n, F(1, 40))
    hi = cp_upper(x, n, F(1, 40))
    return {'lowerEndpoint': bracket(*lo), 'upperEndpoint': bracket(*hi),
            'confidence': '0.95', 'pointwiseOnly': True}


def estimate(x, n):
    counts(x, n)
    return {'x': x, 'n': n, 'proportion': encoded(F(x, n)) if n else None,
            'CP95': cp_interval(x, n)}


def invert_positive(bound, *, bits=26, cp_bits=42):
    """Infimum a with positive lower bound, or 1 if no a<1 rejects (249).

    `bound` returns a rigorous interval for the REAL confidence bound. Ambiguous
    midpoints retain the whole valid bracket: never choose an arbitrary sign.
    """
    require(type(bits) is int and bits >= 1, 'invalid inversion precision')
    left, right = F(0), F(1)
    endlo, endhi = bound(F(1), cp_bits)
    if endhi <= 0:
        return {'status': 'available', 'p': bracket(F(1), F(1)), 'certification': 'no_rejecting_level'}
    for _ in range(bits):
        mid = (left+right)/2
        lo, hi = bound(mid, cp_bits)
        if lo > 0:
            right = mid
        elif hi <= 0:
            left = mid
        elif lo == hi == 0:
            left = mid
        else:
            # Strict boundary might be exactly the grid midpoint. Preserve it.
            return {'status': 'available', 'p': bracket(left, right),
                    'certification': 'sign_unresolved_at_midpoint',
                    'unresolvedLevel': encoded(mid)}
    return {'status': 'available', 'p': bracket(left, right), 'certification': 'certified_rational_bracket'}


def h2_pair(xp, np, xm, nm):
    if not np or not nm:
        return unavailable('zero_answered_denominator')
    def bound(a, bits):
        lower = cp_lower(xp, np, a/2, bits)
        upper = cp_upper(xm, nm, a/2, bits)
        return lower[0]-upper[1], lower[1]-upper[0]
    value = invert_positive(bound)
    value['difference'] = encoded(F(xp, np)-F(xm, nm))
    value['counts'] = {'positive': {'x': xp, 'n': np}, 'negative': {'x': xm, 'n': nm}}
    return value


def unavailable(reason, *, technical=False):
    return {'status': 'technical_unresolved' if technical else 'unavailable', 'reason': reason, 'p': None}


def intersection(components):
    if not components:
        return unavailable('empty_required_components')
    gaps = [c for c in components if c['status'] != 'available']
    if gaps:
        return {**unavailable('required_component_unavailable', technical=any(c['status']=='technical_unresolved' for c in gaps)),
                'gaps': gaps}
    endpoints = [interval(c['p']) for c in components]
    return {'status':'available', 'p':bracket(max(a for a,b in endpoints), max(b for a,b in endpoints))}


def holm_exact(values):
    ordered = sorted(range(len(values)), key=lambda j: (values[j],j))
    adjusted = [F(0)]*len(values)
    previous = F(0)
    for rank, j in enumerate(ordered):
        previous = max(previous, min(F(1), (len(values)-rank)*values[j]))
        adjusted[j] = previous
    return adjusted
