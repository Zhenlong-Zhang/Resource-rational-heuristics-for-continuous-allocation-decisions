"""Independent exact endpoint and window check for conditional controls."""
from fractions import Fraction as F


def check(edges, mode, actual):
    if mode not in ('joint', 'one_second'):
        raise ValueError('Unknown tariff mode')
    winners = {'C1':'E', 'C2':'G', 'C3':'Q', 'C4':'L', 'C5':'F'}
    cards = ('E', 'G', 'H', 'L', 'Q', 'F')
    expected_roster = {(c, winner, rival) for c, winner in winners.items() for rival in cards if rival != winner}
    roster = [(e['condition'], e['winner'], e['rival']) for e in edges]
    if len(roster) != 25 or set(roster) != expected_roster:
        raise ValueError('Independent comparison roster mismatch')
    lo, hi = (F(1, 10000), F(42298379, 200000000000)) if mode == 'joint' else (F(1, 10000), F(196945211, 500000000000))
    left, right, lc, rc = F(0), F(1, 100), True, True
    if len(edges) != 25 or any(e.get('state') != 'COMPLETE' for e in edges):
        raise ValueError('Complete directed inputs required')
    for edge in reversed(edges):
        a, b = F(edge['gpaLower']), F(edge['timeUpper'])
        if b == 0:
            if a <= 0:
                raise ValueError('No strict certificate')
        elif b > 0:
            cut = a/b
            if cut <= right:
                right, rc = cut, False
        else:
            cut = a/b
            if cut >= left:
                left, lc = cut, False
    if left > right or left == right and not (lc and rc):
        raise ValueError('Empty region')
    expected = {'state': 'CERTIFIED_REGION', 'left': str(left), 'leftClosed': lc,
                'right': str(right), 'rightClosed': rc}
    value = min(F(e['gpaLower']) - p*F(e['timeUpper']) for e in edges for p in (lo, hi))
    if actual != {'region': expected, 'windowLower': str(value)}:
        raise ValueError('Independent comparison mismatch')
    return 'PASS'


def check_leaders(rows, leaders):
    """Independently verify the maximum conditional guarantee, retaining ties."""
    valid = []
    anchor = F(1, 10000)
    for row in rows:
        control = row['modes']['joint']['control']
        edges = control['constraints']
        from .conditional_control import calculate
        computed = calculate(edges, 'joint')
        check(edges, 'joint', computed)
        reg = computed['region']
        if reg['state'] != 'CERTIFIED_REGION':
            continue
        a, b = F(reg['left']), F(reg['right'])
        if not ((a < anchor or a == anchor and reg['leftClosed']) and (anchor < b or anchor == b and reg['rightClosed'])):
            continue
        bound = F(computed['windowLower'])
        old = F(control['baselineReachRight'])
        if not ((b > old or b == old and reg['rightClosed'] and control['baselineReachOpen']) and
                bound > F(control['baselineGlobalMarginLower']) and bound > 0):
            continue
        primary = min(F(e['gpaLower'])-p*F(e['timeUpper']) for p in (anchor,F(1,1000)) for e in edges)
        start = min(F(e['gpaLower'])-anchor*F(e['timeUpper']) for e in edges)
        valid.append((row['setting_id'], b, reg['rightClosed'], bound, start, primary))
    primary = [r for r in valid if r[5] > 0]
    pool = primary or valid
    if not pool:
        expected = []
    else:
        keys = [(r[5],) if primary else (r[1],r[2],r[3],r[4]) for r in pool]
        maximum = max(keys)
        expected = sorted(r[0] for r, k in zip(pool, keys) if k == maximum)
    if expected != leaders:
        raise ValueError('Conditional ranking mismatch')
    return 'PASS'
