"""Independent arithmetic readback of Q's conditional partial contributions.

The caller binds the inputs; passing this reader does not establish their origin
or historical parity. G actor events are replayed by g_actor_reference.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from math import isfinite, isqrt

from . import common_cost_baselines, external_reference, g_actor_reference


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _add(a, b):
    return a[0] + b[0], a[1] + b[1]


def _mul(a, b):
    p = [x*y for x in a for y in b]
    return min(p), max(p)


def _dyadic(a):
    """Outward-round independent products to bound later rational cost."""
    if a[0] == a[1]:
        return a
    scale = 1 << 192
    return F((a[0]*scale).__floor__(), scale), F((a[1]*scale).__ceil__(), scale)


@lru_cache(maxsize=201000)
def _utility(index, latent, budget):
    delta = budget*index - latent*1000000
    unit = 1 << 96
    n = abs(delta)*unit*unit
    lo = isqrt(n//1000000)
    hi = lo + (lo*lo*1000000 != n)
    return (-F(2*hi, unit), -F(2*lo, unit)) if delta < 0 else (F(lo, unit), F(hi, unit))


def _check(actual, expected):
    _need(isinstance(actual, list) and len(actual) == 2, 'Interval shape')
    lo, hi = map(F, actual)
    _need(lo <= expected[0] <= expected[1] <= hi, 'Independent interval containment')
    # Reject vacuous enclosures as well as reversed or non-containing intervals.
    _need((hi-lo) - (expected[1]-expected[0]) <= F(1, 10**9), 'Excess interval width')


@lru_cache(maxsize=10000)
def _unique(display, budget, loss, chosen):
    """Independently check strict exact-grid separation at fixed precision."""
    a, b = (F(x)*10 for x in display)
    unit = 10**96
    def score(value):
        value = F(value, 1000000)
        n, d = abs(value).numerator, abs(value).denominator
        k = isqrt(n*unit*unit//d)
        low = F(k, unit)
        high = low if k*k*d == n*unit*unit else F(k+1, unit)
        return (low, high) if value >= 0 else (-loss*high, -loss*low)
    def gap(j):
        x, y = score(budget*j-100000*a), score(budget*(1000-j)-100000*b)
        low, high = x[0]-y[1], x[1]-y[0]
        return (F(), max(-low, high)) if low <= 0 <= high else (min(abs(low), abs(high)), max(abs(low), abs(high)))
    ceiling = gap(chosen)[1]
    return all(gap(j)[0] > ceiling for j in range(1001) if j != chosen)


def verify(root, candidate):
    """Recompute full report support and check candidate; no provenance claimed."""
    task, display = root['task'], root['display']
    budget, fee = task['total_millihours'], task['cost_millihours']
    _need(type(budget) is int and type(fee) is int and fee > 0 and budget > 2*fee,
          'Budget and fee')
    _need(root['orderedPhysical'] in (['A', 'B'], ['B', 'A']) and
          task['alpha'] == .5 and task['loss_multiplier'] == 2 and
          task['allocation_denominator'] == 1000, 'Supported scope')
    for key in ('report_width', 'gpa_baseline', 'gpa_scale'):
        _need(type(task[key]) in (int, float) and isfinite(task[key]), 'Finite parameters')
    _need(task['report_width'] > 0 and task['gpa_scale'] > 0, 'Positive width and scale')
    logs, reports = root['logsHex'], display['singleReport']
    _need(len(logs) == 2 and all(len(row) == 100 and
          all(isfinite(float.fromhex(x)) for x in row) for row in logs), 'Prior support')
    _need(display.get('orderEquivalent') is True and len(reports) == 2 and
          all(len(row) == 100 for row in reports), 'Display support')
    for row in reports:
        for value in row:
            common_cost_baselines._tenths(value)
    _need(candidate['schema'] == 'q-portable-bounded-v1' and
          candidate['status'] == 'UNAUTHENTICATED_PARTIAL_CONTRIBUTIONS' and
          candidate['netValue'] is None and candidate['scope'] ==
          'real-exp dyadic160 law; partial certified paths only; no historical parity' and
          len(candidate['byOrder']) == len(candidate['controllers']) == 2, 'Candidate scope')
    controls = candidate['controllers']
    for order, slots in enumerate(((0, 1), (1, 0))):
        c = controls[order]
        physical = [root['orderedPhysical'][i] for i in slots]
        seq = [('retrieve_rule', 'fixed_two'), ('read_scalar', 'initial_budget'),
               ('read_scalar', 'question_fee'), ('add_subtract', 'fee_plus_fee'),
               ('compare', 'two_question_affordability'), ('random_order_half', 'declared_fair_device')]
        for person in physical:
            seq.extend([('read_scalar', 'physical_label_'+person), ('request_execution', 'request_'+person),
                        ('read_scalar', 'report_'+person), ('read_scalar', 'updated_display_'+person),
                        ('store', 'completed_flag_'+person), ('local_access', 'fixed_sequence_'+person),
                        ('compare', 'sequence_continue_'+person)])
        expected_events = [{'id': f'Q-control-{order}:{i}', 'operation': op, 'coefficientId': op,
                            'count': 1, 'inputRef': ref} for i, (op, ref) in enumerate(seq)]
        _need(c['orderId'] == order and c['physicalQuestionOrder'] ==
              physical and c['events'] == expected_events and c['actualQuestionCount'] == 2 and
              c['gameDebitEach'] == fee and c['remainingBudget'] == budget-2*fee and
              F(c['knownSeconds']) == F(54, 5) and c['symbols'] ==
              {'random_order_half': 1, 'store': 2, 'local_access': 2} and
              c['weight'] == '1/2' and c['grant'] ==
              'fair_coin_and_auto_update; request_execution_excludes_report_reads', 'Controller')
    laws = [external_reference.root_law(tuple(row)) for row in logs]
    channel = external_reference.channel(F(task['report_width']))
    joint, marg = [], []
    for law in laws:
        rows = [[_dyadic(_mul(law[n], channel[n][y])) for y in range(100)] for n in range(100)]
        joint.append(rows)
        marg.append([(sum((rows[n][y][0] for n in range(100)), F()),
                      min(F(1), sum((rows[n][y][1] for n in range(100)), F())))
                     for y in range(100)])
    blank = lambda: {'gpa': (F(), F()), 'known': (F(), F()),
                     'symbols': defaultdict(lambda: (F(), F())), 'unresolved': (F(), F()),
                     'unresolvedControllerKnown': (F(), F()),
                     'unresolvedControllerSymbols': defaultdict(lambda: (F(), F())), 'resolvedCount': 0}
    out = [blank(), blank()]
    states, moments = {}, {}
    remaining = budget-2*fee
    for y0 in range(100):
        for y1 in range(100):
            visible = (reports[0][y0], reports[1][y1])
            if visible not in states:
                derived = {'id': root['id'], 'task': dict(task, total_millihours=remaining),
                           'display': {'root': list(visible)}}
                state = common_cost_baselines.evaluate_g(derived)
                g_actor_reference.verify(list(visible), remaining, task['loss_multiplier'],
                                         state['actor'], state['ledger'])
                states[visible] = state
            state = states[visible]
            mass = _mul(marg[0][y0], marg[1][y1])
            half = (mass[0]/2, mass[1]/2)
            unique = state['certificate']['status'] == 'CERTIFIED_UNIQUE'
            if unique:
                index = state['actor']['chosen']
                _need(type(index) is int and 0 <= index <= 1000 and
                      state['certificate']['chosen'] == index and
                      state['ledger']['pathStatus'] == 'complete-actor-path', 'Certified state')
                _need(_unique(visible, remaining, F.from_float(float(task['loss_multiplier'])), index),
                      'Independent strict G certificate')
                ms = []
                for slot, y, j in ((0, y0, index), (1, y1, 1000-index)):
                    key = slot, y, j
                    if key not in moments:
                        value = (F(), F())
                        for n in range(100):
                            value = _add(value, _mul(joint[slot][n][y], _utility(j, n+1, remaining)))
                        moments[key] = value
                    ms.append(moments[key])
                baseline, scale = 2*F(task['gpa_baseline']), F(task['gpa_scale'])
                gpa = _add(_mul((baseline, baseline), mass),
                           _mul((scale, scale), _add(_mul(ms[0], marg[1][y1]),
                                                     _mul(marg[0][y0], ms[1]))))
            for order, target in enumerate(out):
                if not unique:
                    target['unresolved'] = _add(target['unresolved'], half)
                    target['unresolvedControllerKnown'] = _add(target['unresolvedControllerKnown'],
                                                               _mul(half, (F(54, 5),)*2))
                    for name, count in controls[order]['symbols'].items():
                        target['unresolvedControllerSymbols'][name] = _add(
                            target['unresolvedControllerSymbols'][name], _mul(half, (F(count),)*2))
                    continue
                target['resolvedCount'] += 1
                target['gpa'] = _add(target['gpa'], (gpa[0]/2, gpa[1]/2))
                ledger = state['ledger']
                known = F(54, 5) + F(ledger['knownSeconds'])
                _need(known >= 0, 'Nonnegative duration')
                target['known'] = _add(target['known'], _mul(half, (known, known)))
                for mapping in (controls[order]['symbols'], ledger['symbolicUnknownSeconds']):
                    for name, count in mapping.items():
                        _need(type(count) is int and count >= 0, 'Symbol count')
                        target['symbols'][name] = _add(target['symbols'][name], _mul(half, (F(count),)*2))
    for order, expected in enumerate(out):
        got = candidate['byOrder'][order]
        _need(got['resolvedCount'] == expected['resolvedCount'], 'Resolved count')
        expected['unresolved'] = (expected['unresolved'][0], min(F(1, 2), expected['unresolved'][1]))
        for key in ('gpa', 'known', 'unresolved', 'unresolvedControllerKnown'):
            _check(got[key], expected[key])
        for key in ('symbols', 'unresolvedControllerSymbols'):
            _need(set(got[key]) == set(expected[key]), 'Symbol roster')
            for name, value in expected[key].items():
                _check(got[key][name], value)
    return {'status': 'PASS_INDEPENDENT_PARTIAL_ARITHMETIC',
            'scope': 'caller-bound inputs; no historical parity or provenance'}
