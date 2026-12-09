"""Exact displayed-score certificate for the G allocation candidate.

This certifies a candidate conditional on displayed inputs; it does not
authenticate those inputs or verify the actor's operation trace.
"""
from fractions import Fraction
from math import isfinite, isqrt


def _score(surplus, loss, scale):
    numerator, denominator = abs(surplus).numerator, abs(surplus).denominator
    k = isqrt(numerator * scale * scale // denominator)
    lo = Fraction(k, scale)
    hi = lo if k*k*denominator == numerator*scale*scale else Fraction(k+1, scale)
    return (lo, hi) if surplus >= 0 else (-loss*hi, -loss*lo)


def _gap(a, b, budget, loss, index, scale):
    x = Fraction(budget*index - 100000*a, 1000000)
    y = Fraction(budget*(1000-index) - 100000*b, 1000000)
    xlo, xhi = _score(x, loss, scale)
    ylo, yhi = _score(y, loss, scale)
    lo, hi = xlo-yhi, xhi-ylo
    return (Fraction(), max(-lo, hi)) if lo <= 0 <= hi else (min(abs(lo), abs(hi)), max(abs(lo), abs(hi)))


def certify(display, budget, loss, actor):
    """Certify a unique exact-grid optimum; report unresolved otherwise."""
    if (type(display) is not list or len(display) != 2 or
            any(type(x) is not str for x in display) or type(budget) is not int or budget <= 0 or
            type(loss) not in (float, int) or not isfinite(loss) or loss <= 0):
        raise ValueError('Unsupported displayed task')
    try:
        a, b = (Fraction(x)*10 for x in display)
    except (ValueError, ZeroDivisionError):
        raise ValueError('Invalid displayed need') from None
    if any(x.denominator != 1 or not 10 <= x <= 1000 for x in (a, b)):
        raise ValueError('Displayed need must have one-decimal precision')
    if actor.get('actorIdentity') != 'G-crossing-scalar-f64-fixed-lower-v1':
        raise ValueError('Unexpected actor identity')
    choice = actor.get('chosen')
    if actor.get('actorStatus') == 'ambiguous' and choice is None:
        return {'status': 'UNRESOLVED', 'reason': 'actor near-tie guard'}
    if actor.get('actorStatus') != 'candidate' or type(choice) is not int or not 0 <= choice <= 1000:
        raise ValueError('Invalid actor candidate')
    for digits in (12, 24, 48, 96):
        bounds = [_gap(int(a), int(b), budget, Fraction.from_float(float(loss)), j, 10**digits)
                  for j in range(1001)]
        upper = bounds[choice][1]
        candidates = [j for j, pair in enumerate(bounds) if pair[0] <= upper]
        if candidates == [choice]:
            return {'status': 'CERTIFIED_UNIQUE', 'grid': 1001, 'chosen': choice,
                    'decimalDigits': digits, 'chosenUpper': str(upper),
                    'smallestCompetitorLower': str(min(bounds[j][0] for j in range(1001) if j != choice))}
    return {'status': 'UNRESOLVED', 'reason': 'overlapping exact enclosures; equality not inferred',
            'grid': 1001, 'possibleCompetitors': candidates}
