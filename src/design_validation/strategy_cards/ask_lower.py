"""Fixed physical-A question followed by displayed-lower allocation.

This is an ideal continuous report-law calculation, not a source64 runner or
historical replay. Request failures before debit and extra personal costs are
not modeled. Inputs use the public strategy_cards root adapter's format.
"""
from fractions import Fraction as F
from math import isfinite

from . import external_bounds as law
from ..operation_costs.noask import utility

SCALE = 1 << 160
KNOWN = {'retrieve_rule': F(1, 4), 'read_scalar': F(1, 2),
         'compare': F(1, 4), 'add_subtract': F(1, 2),
         'multiply_divide': F(1), 'request_execution': F(53, 20),
         'common_execution': F(53, 20)}


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def target(display):
    from .fixed import guesses
    _need(isinstance(display, list) and len(display) == 2, 'Two displayed means')
    a, b = map(int, guesses(display))
    return 500 if a == b else 1000 if a < b else 0


def ledger(index):
    _need(index in (0, 500, 1000), 'Displayed lower index')
    counts = {'retrieve_rule': 2, 'read_scalar': 8,
              'compare': 5 if index == 500 else 6, 'request_execution': 1,
              'store': 1, 'add_subtract': 1, 'abs': 1,
              'multiply_divide': 1, 'local_access': 1, 'native_select': 1,
              'common_execution': 1}
    known = sum((KNOWN[k] * n for k, n in counts.items() if k in KNOWN), F())
    symbols = {k: n for k, n in counts.items() if k not in KNOWN}
    return {'counts': counts, 'knownSeconds': str(known), 'symbols': symbols,
            'oneSecondMemberSeconds': str(known + sum(symbols.values()))}


def _add(items):
    pairs = list(items)
    return sum((x[0] for x in pairs), F()), sum((x[1] for x in pairs), F())


def _mul(a, b):
    products = [x*y for x in a for y in b]
    return min(products), max(products)


def _encode(x):
    return [str(z) for z in x]


def _joint(a, b):
    """Outward quantize each joint atom, before marginalization."""
    lo, hi = a[0]*b[0], a[1]*b[1]
    return F((lo*SCALE).__floor__(), SCALE), min(F(1), F((hi*SCALE).__ceil__(), SCALE))


def evaluate(root):
    """Evaluate a public prepared root; return 100 branches and interval totals.

    Requires positive remaining budget after the successful question.  This
    intentionally rejects unaffordable and zero-remaining fallback paths.
    """
    t = root['task']
    budget, fee = t['total_millihours'], t['cost_millihours']
    _need(type(budget) is int and type(fee) is int and budget > fee > 0,
          'Positive post-debit budget required')
    _need(t['alpha'] == .5 and t['loss_multiplier'] == 2 and
          t['allocation_denominator'] == 1000, 'Supported payoff')
    _need(all(type(t[k]) in (int, float) and isfinite(t[k]) for k in
              ('report_width', 'gpa_baseline', 'gpa_scale')) and
          t['report_width'] > 0 and t['gpa_scale'] > 0, 'Finite task parameters')
    order = root['orderedPhysical']
    _need(order in (['A', 'B'], ['B', 'A']), 'Physical/display mapping')
    slot = order.index('A')
    logs = root['logsHex']
    _need(len(logs) == 2 and all(len(x) == 100 and
          all(isfinite(float.fromhex(v)) for v in x) for x in logs), 'Finite ordered priors')
    display = root['display']
    _need(display.get('orderEquivalent') is True and len(display['root']) == 2 and
          len(display['singleReport']) == 2 and
          all(len(x) == 100 for x in display['singleReport']), 'Complete display census')
    target(display['root'])
    priors = [law.prior(tuple(x)) for x in logs]
    channel = law.channel(F(t['report_width']))
    vectors = {j: [utility((budget-fee)*j, n) for n in range(1, 101)]
               for j in (0, 500, 1000)}
    baseline, scale = 2*F(t['gpa_baseline']), F(t['gpa_scale'])
    rows, scores, masses, known, member = [], [], [], [], []
    symbol_terms = {}
    for y in range(100):
        visible = list(display['root'])
        visible[slot] = display['singleReport'][slot][y]
        j = target(visible)
        joint = [_joint(priors[slot][n], channel[n][y]) for n in range(100)]
        mass = _add(joint)
        mass = (mass[0], min(F(1), mass[1]))
        _need(0 <= mass[0] <= mass[1] <= 1, 'Report mass')
        u0 = _add(_mul(a, b) for a, b in zip(joint, vectors[j if slot == 0 else 1000-j]))
        u1 = _add(_mul(a, b) for a, b in zip(priors[1-slot], vectors[1000-j if slot == 0 else j]))
        score = _add([_mul((baseline, baseline), mass),
                      _mul((scale, scale), _add([u0, _mul(mass, u1)]))])
        cost = ledger(j)
        rows.append({'report': y+1, 'display': visible, 'target': j,
                     'massInterval': _encode(mass), 'weightedGPAInterval': _encode(score),
                     'ledger': cost})
        scores.append(score); masses.append(mass)
        known.append(_mul(mass, (F(cost['knownSeconds']),)*2))
        member.append(_mul(mass, (F(cost['oneSecondMemberSeconds']),)*2))
        for name, n in cost['symbols'].items():
            symbol_terms.setdefault(name, []).append(_mul(mass, (F(n), F(n))))
    total_mass = _add(masses)
    _need(total_mass[0] <= 1 <= total_mass[1], 'Complete report mass')
    return {'schema': 'fixed-physical-a-ask-displayed-lower-v1', 'id': root['id'],
            'physicalRecipient': 'A', 'orderedSlot': slot, 'questions': 1,
            'initialBudget': budget, 'successfulDebit': fee, 'remainingBudget': budget-fee,
            'dyadicDenominator': SCALE, 'rows': rows,
            'reportMassInterval': _encode(total_mass), 'expectedGPAInterval': _encode(_add(scores)),
            'expectedKnownSecondsInterval': _encode(_add(known)),
            'expectedMemberSecondsInterval': _encode(_add(member)),
            'expectedSymbolCountsIntervals': {k: _encode(_add(v)) for k, v in symbol_terms.items()},
            'scope': 'ideal real-exp report law; successful update only; no pre-debit failure or historical parity',
            'costScope': 'shared post-request reads and task-provided update; one-second unknown primitives illustrative; extra costs unmodeled'}
