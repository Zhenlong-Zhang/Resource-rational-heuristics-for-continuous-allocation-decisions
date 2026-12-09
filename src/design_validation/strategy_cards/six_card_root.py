"""Checked six-card root inputs for conservative menu comparisons.

The caller must authenticate the prepared root. A root with unresolved G or Q
states is retained as unavailable and never substituted with a point value.
"""
from fractions import Fraction
from . import (ask_each_g, ask_each_g_reference, ask_lower, ask_lower_reference,
               cheap_card_costs, g_score)


def _sum(intervals):
    return [str(sum((Fraction(x[i]) for x in intervals), Fraction())) for i in (0, 1)]


def evaluate(root):
    identity = root['id']
    if (type(identity) is not list or len(identity) != 3 or
            identity[0] not in ('C1', 'C2', 'C3', 'C4', 'C5') or
            type(identity[1]) is not int or not 0 <= identity[1] < 9 or
            type(identity[2]) is not int or not 1 <= identity[2] <= 10):
        raise ValueError('Expected fixed-design root identity')
    cheap = cheap_card_costs.evaluate(root)
    g = g_score.evaluate(root)
    n = ask_lower.evaluate(root)
    ncheck = ask_lower_reference.check(root, n)
    q = ask_each_g.evaluate(root)
    qcheck = ask_each_g_reference.verify(root, q)
    return _assemble(identity, cheap, g, n, ncheck, q, qcheck)


def _assemble(identity, cheap, g, n, ncheck, q, qcheck):
    unresolved = [order['unresolved'] for order in q['byOrder']]
    if g['status'] != 'CERTIFIED_UNIQUE' or any(Fraction(v[1]) > 0 for v in unresolved):
        return {'id': identity, 'status': 'UNAVAILABLE_UNRESOLVED', 'G': g, 'N': n,
                'NCheck': ncheck, 'Q': q, 'QCheck': qcheck, 'cheap': cheap,
                'rows': None, 'scope': 'no full six-card comparison on unresolved paths'}
    def row(card, gpa, seconds):
        return {'condition': identity[0], 'variant': identity[1], 'main': identity[2],
                'card': card, 'gpa': gpa, 'seconds': seconds}
    rows = [row(x['card'], x['gpa'], [x['oneSecondMemberSeconds']]*2) for x in cheap['rows']]
    rows.append(row('G', g['gpa'], [g['state']['ledger']['oneSecondMemberSeconds']]*2))
    rows.append(row('N', n['expectedGPAInterval'], n['expectedMemberSecondsInterval']))
    q_gpa = _sum([order['gpa'] for order in q['byOrder']])
    q_time = _sum([value for order in q['byOrder']
                   for value in [order['known'], *order['symbols'].values()]])
    rows.append(row('Q', q_gpa, q_time))
    return {'id': identity, 'status': 'CHECKED_CONDITIONAL_ROOT', 'rows': rows,
            'G': g, 'N': n, 'NCheck': ncheck, 'Q': q, 'QCheck': qcheck, 'cheap': cheap,
            'scope': 'real-exp numerical bounds; one-second unknown operations; N extra costs unmodeled; not historical parity',
            'checks': {'cheap': cheap['check'], 'G': g['traceCheck'], 'N': ncheck, 'Q': qcheck}}


def verify(root, result):
    """Recompute checks and reject changed derived rows or component values."""
    if result.get('id') != root['id']:
        raise ValueError('Root identity differs')
    cheap = cheap_card_costs.evaluate(root)
    g = g_score.evaluate(root)
    if result.get('cheap') != cheap or result.get('G') != g:
        raise ValueError('Fixed-card producer or checks differ')
    n, q = result['N'], result['Q']
    expected = _assemble(root['id'], cheap, g, n, ask_lower_reference.check(root, n),
                         q, ask_each_g_reference.verify(root, q))
    if result != expected:
        raise ValueError('Six-card root or uncertainty scope differs')
    return {'status': 'PASS_CONDITIONAL_ROOT', 'rootStatus': result['status'],
            'scope': 'caller-bound root; not historical parity'}
