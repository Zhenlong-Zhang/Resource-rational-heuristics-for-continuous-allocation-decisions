"""Recompute strict price regions from caller-supplied directed comparisons."""
from fractions import Fraction as F
from .strict_price_regions import strict_region

CONDITIONS = ('C1', 'C2', 'C3', 'C4', 'C5')
CARDS = ('E', 'G', 'H', 'L', 'Q', 'F')
WINNERS = dict(zip(CONDITIONS, ('E', 'G', 'Q', 'L', 'F')))
WINDOWS = {'joint': ('1/10000', '42298379/200000000000'),
           'one_second': ('1/10000', '196945211/500000000000')}


def calculate(edges, mode):
    if mode not in WINDOWS:
        raise ValueError('Unknown tariff mode')
    expected = {(c, WINNERS[c], x) for c in CONDITIONS for x in CARDS if x != WINNERS[c]}
    roster = [(e['condition'], e['winner'], e['rival']) for e in edges]
    if len(roster) != 25 or set(roster) != expected:
        raise ValueError('Complete 25-edge roster required')
    region = strict_region(edges, ['0', '1/100'])
    if any(e.get('state') != 'COMPLETE' for e in edges):
        return {'region': region, 'windowLower': None}
    lo, hi = map(F, WINDOWS[mode])
    lower = min(F(e['gpaLower']) - p*F(e['timeUpper']) for e in edges for p in (lo, hi))
    return {'region': region, 'windowLower': str(lower)}
