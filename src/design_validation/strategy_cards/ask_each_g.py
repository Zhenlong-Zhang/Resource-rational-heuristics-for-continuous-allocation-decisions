"""Bounded fixed-two-question Q evaluation, conditional on supplied inputs.

The two reports are conditionally independent across recipients. This is a
real-exp interval law, not authentication or historical numerical parity.
Only uniquely certified G paths contribute to the partial value and cost.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from math import isfinite, isqrt

from . import external_bounds, common_cost_baselines, g_actor_reference, q_controller

SCALE = 1 << 160


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _add(a, b):
    return a[0] + b[0], a[1] + b[1]


def _mul(a, b):
    values = [x*y for x in a for y in b]
    return min(values), max(values)


def _joint(a, b):
    lo, hi = a[0]*b[0], a[1]*b[1]
    return F((lo*SCALE).__floor__(), SCALE), min(F(1), F((hi*SCALE).__ceil__(), SCALE))


def _laws(root):
    priors = [external_bounds.prior(tuple(row)) for row in root['logsHex']]
    channel = external_bounds.channel(F(root['task']['report_width']))
    joint, marginal = [], []
    for prior in priors:
        rows = [[_joint(prior[n], channel[n][y]) for y in range(100)] for n in range(100)]
        marg = [(sum((rows[n][y][0] for n in range(100)), F()),
                 min(F(1), sum((rows[n][y][1] for n in range(100)), F()))) for y in range(100)]
        _need(sum(x[0] for x in marg) <= 1 <= sum(x[1] for x in marg), 'Report mass enclosure')
        joint.append(rows)
        marginal.append(marg)
    return joint, marginal


@lru_cache(maxsize=201000)
def _utility(index, latent, budget):
    delta = budget*index - latent*1000000
    unit = 1 << 80
    n = abs(delta)*unit*unit
    lo = isqrt(n//1000000)
    hi = lo + (lo*lo*1000000 != n)
    return (-F(2*hi, unit), -F(2*lo, unit)) if delta < 0 else (F(lo, unit), F(hi, unit))


def evaluate(root):
    """Evaluate all 100 x 100 report pairs and both fair question orders.

    The result reports resolved contributions only, with unresolved probability
    separately bounded. Unknown event durations remain symbolic; no net value,
    complete expectation, source authentication, or human observation is claimed.
    """
    task, display = root['task'], root['display']
    budget, fee = task['total_millihours'], task['cost_millihours']
    controls = q_controller.controllers(root['orderedPhysical'], budget, fee)
    _need(task['alpha'] == .5 and task['loss_multiplier'] == 2 and
          task['allocation_denominator'] == 1000, 'Supported payoff')
    _need(all(type(task[k]) in (int, float) and isfinite(task[k]) for k in
              ('report_width', 'gpa_baseline', 'gpa_scale')) and
          task['report_width'] > 0 and task['gpa_scale'] > 0, 'Finite task parameters')
    logs = root['logsHex']
    _need(len(logs) == 2 and all(len(row) == 100 and
          all(isfinite(float.fromhex(x)) for x in row) for row in logs), 'Finite ordered priors')
    reports = display['singleReport']
    _need(display.get('orderEquivalent') is True and len(reports) == 2 and
          all(len(row) == 100 for row in reports), 'Complete ordered report displays')
    # Validate even displays that might otherwise occur only on zero-mass paths.
    for row in reports:
        for value in row:
            common_cost_baselines._tenths(value)
    joint, marginal = _laws(root)
    remaining = budget - 2*fee
    baseline, scale = 2*F(task['gpa_baseline']), F(task['gpa_scale'])
    summaries = [dict(gpa=(F(), F()), known=(F(), F()), symbols=defaultdict(lambda: (F(), F())),
                      unresolved=(F(), F()), unresolvedControllerKnown=(F(), F()),
                      unresolvedControllerSymbols=defaultdict(lambda: (F(), F())),
                      resolvedCount=0) for _ in range(2)]
    states, moments = {}, {}
    for y0 in range(100):
        for y1 in range(100):
            visible = (reports[0][y0], reports[1][y1])
            if visible not in states:
                derived = {'id': root['id'], 'task': dict(task, total_millihours=remaining),
                           'display': {'root': list(visible)}}
                states[visible] = common_cost_baselines.evaluate_g(derived)
                state = states[visible]
                g_actor_reference.verify(list(visible), remaining, task['loss_multiplier'],
                                         state['actor'], state['ledger'])
            state = states[visible]
            mass = _joint(marginal[0][y0], marginal[1][y1])
            half_mass = (mass[0]/2, mass[1]/2)
            unique = state['certificate']['status'] == 'CERTIFIED_UNIQUE'
            if unique:
                index = state['actor']['chosen']
                _need(state['certificate']['chosen'] == index and
                      state['ledger']['pathStatus'] == 'complete-actor-path', 'Certified actor and cost')
                ms = []
                for slot, y, j in ((0, y0, index), (1, y1, 1000-index)):
                    key = (slot, y, j)
                    if key not in moments:
                        value = (F(), F())
                        for n in range(100):
                            value = _add(value, _mul(joint[slot][n][y], _utility(j, n+1, remaining)))
                        moments[key] = value
                    ms.append(moments[key])
                gpa = _add(_mul((baseline, baseline), _mul(marginal[0][y0], marginal[1][y1])),
                           _mul((scale, scale), _add(_mul(ms[0], marginal[1][y1]),
                                                     _mul(marginal[0][y0], ms[1]))))
            for order, out in enumerate(summaries):
                if not unique:
                    out['unresolved'] = _add(out['unresolved'], half_mass)
                    control = controls[order]
                    known = F(control['knownSeconds'])
                    out['unresolvedControllerKnown'] = _add(out['unresolvedControllerKnown'],
                                                             _mul(half_mass, (known, known)))
                    for name, count in control['symbols'].items():
                        out['unresolvedControllerSymbols'][name] = _add(
                            out['unresolvedControllerSymbols'][name], _mul(half_mass, (F(count), F(count))))
                    continue
                out['resolvedCount'] += 1
                out['gpa'] = _add(out['gpa'], (gpa[0]/2, gpa[1]/2))
                control, ledger = controls[order], state['ledger']
                known = F(control['knownSeconds']) + F(ledger['knownSeconds'])
                out['known'] = _add(out['known'], _mul(half_mass, (known, known)))
                for mapping in (control['symbols'], ledger['symbolicUnknownSeconds']):
                    for name, count in mapping.items():
                        _need(type(count) is int and count >= 0, 'Nonnegative event count')
                        out['symbols'][name] = _add(out['symbols'][name], _mul(half_mass, (F(count), F(count))))
    def encode(pair):
        return [str(x) for x in pair]
    for out in summaries:
        out['unresolved'] = (out['unresolved'][0], min(F(1, 2), out['unresolved'][1]))
        for key in ('gpa', 'known', 'unresolved', 'unresolvedControllerKnown'):
            out[key] = encode(out[key])
        for key in ('symbols', 'unresolvedControllerSymbols'):
            out[key] = {k: encode(v) for k, v in sorted(out[key].items())}
    return {'schema': 'q-portable-bounded-v1', 'status': 'UNAUTHENTICATED_PARTIAL_CONTRIBUTIONS',
            'byOrder': summaries, 'controllers': controls, 'netValue': None,
            'scope': 'real-exp dyadic160 law; partial certified paths only; no historical parity'}
