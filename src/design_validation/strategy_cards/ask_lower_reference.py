"""Independent real-exp interval reader for the fixed-A lower rule.

The independently normalized 52-digit law is not a historical receipt.  Its
intervals must be contained by the producer's 44-digit, dyadic160 enclosures.
Valid independently rounded intervals can fail this conservative check.
"""
from decimal import Decimal, InvalidOperation
from fractions import Fraction as F
from math import isfinite, isqrt

from . import external_reference as ext


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _sum(values):
    values = list(values)
    return sum((x[0] for x in values), F()), sum((x[1] for x in values), F())


def _product(x, y):
    z = [a*b for a in x for b in y]
    return min(z), max(z)


def _dyadic(pair):
    """Outward-round independent joint masses before summing them."""
    if pair[0] == pair[1]:
        return pair
    scale = 1 << 192
    return F((pair[0]*scale).__floor__(), scale), F((pair[1]*scale).__ceil__(), scale)


def _contains(actual, independent, message):
    _need(isinstance(actual, list) and len(actual) == 2, message)
    lo, hi = map(F, actual)
    _need(lo <= independent[0] <= independent[1] <= hi and hi-lo <= F(1, 10**12), message)


def _target(values):
    _need(isinstance(values, list) and len(values) == 2, 'Two displays')
    try:
        a, b = [Decimal(x) if type(x) is str else Decimal('NaN') for x in values]
        _need(all(x.is_finite() and 1 <= x <= 100 and x*10 == (x*10).to_integral_value()
                  for x in (a, b)), 'One-decimal displays')
    except InvalidOperation as e:
        raise ValueError('Invalid display') from e
    return 500 if a == b else 1000 if a < b else 0


def _utility(budget, share, need):
    value = budget*share - 1_000_000*need
    den = 1 << 96
    rad = abs(value)*den*den
    lo = isqrt(rad//1_000_000)
    hi = lo + (lo*lo*1_000_000 != rad)
    return (-F(2*hi, den), -F(2*lo, den)) if value < 0 else (F(lo, den), F(hi, den))


def check(root, result):
    """Recompute 100 report branches independently; raise ValueError on mismatch."""
    task = root['task']
    budget, fee = task['total_millihours'], task['cost_millihours']
    _need(type(budget) is int and type(fee) is int and budget > fee > 0 and
          task['alpha'] == .5 and task['loss_multiplier'] == 2 and
          task['allocation_denominator'] == 1000, 'Supported successful debit')
    _need(all(type(task[k]) in (int, float) and isfinite(task[k]) for k in
              ('report_width', 'gpa_baseline', 'gpa_scale')) and
          task['report_width'] > 0 and task['gpa_scale'] > 0, 'Finite task')
    order = root['orderedPhysical']
    _need(order in (['A', 'B'], ['B', 'A']), 'Physical order')
    slot = order.index('A')
    expected = {'schema': 'fixed-physical-a-ask-displayed-lower-v1', 'id': root['id'],
                'physicalRecipient': 'A', 'orderedSlot': slot, 'questions': 1,
                'initialBudget': budget, 'successfulDebit': fee, 'remainingBudget': budget-fee,
                'dyadicDenominator': 1 << 160}
    _need(all(result.get(k) == v for k, v in expected.items()), 'Result identity')
    _need(result.get('scope') == 'ideal real-exp report law; successful update only; no pre-debit failure or historical parity'
          and result.get('costScope') == 'shared post-request reads and task-provided update; one-second unknown primitives illustrative; extra costs unmodeled', 'Result scope')
    logs = root['logsHex']
    _need(len(logs) == 2 and all(len(row) == 100 and
          all(isfinite(float.fromhex(x)) for x in row) for row in logs), 'Finite prior')
    prior = [ext.root_law(tuple(row)) for row in logs]
    channel = ext.channel(F(task['report_width']))
    display = root['display']
    _need(display.get('orderEquivalent') is True and len(display['root']) == 2 and
          len(display['singleReport']) == 2 and
          all(len(row) == 100 for row in display['singleReport']), 'Display census')
    _target(display['root'])
    rows = result['rows']
    _need(len(rows) == 100, '100 report branches')
    totals, masses, knowns, members, symbols = [], [], [], [], {}
    for y, row in enumerate(rows):
        visible = list(display['root']); visible[slot] = display['singleReport'][slot][y]
        j = _target(visible)
        _need(row['report'] == y+1 and row['display'] == visible and row['target'] == j,
              'Branch and physical slot')
        weights = [_dyadic(_product(prior[slot][n], channel[n][y])) for n in range(100)]
        mass = _sum(weights); mass = mass[0], min(F(1), mass[1])
        shares = (j, 1000-j)
        first = _sum(_product(weights[n], _utility(budget-fee, shares[slot], n+1))
                     for n in range(100))
        other = _sum(_product(prior[1-slot][n], _utility(budget-fee, shares[1-slot], n+1))
                     for n in range(100))
        base, scale = 2*F(task['gpa_baseline']), F(task['gpa_scale'])
        score = _sum([_product((base, base), mass),
                      _product((scale, scale), _sum([first, _product(mass, other)]))])
        _contains(row['massInterval'], mass, 'Independent report mass')
        _contains(row['weightedGPAInterval'], score, 'Independent GPA')
        counts = {'retrieve_rule': 2, 'read_scalar': 8, 'compare': 5 if j == 500 else 6,
                  'request_execution': 1, 'store': 1, 'add_subtract': 1, 'abs': 1,
                  'multiply_divide': 1, 'local_access': 1, 'native_select': 1,
                  'common_execution': 1}
        coefficients = {'retrieve_rule': F(1,4), 'read_scalar': F(1,2), 'compare': F(1,4),
                        'request_execution': F(53,20), 'add_subtract': F(1,2),
                        'multiply_divide': F(1), 'common_execution': F(53,20)}
        known = sum((coefficients[k]*v for k,v in counts.items() if k in coefficients), F())
        unknown = {k:v for k,v in counts.items() if k not in coefficients}
        _need(row['ledger'] == {'counts': counts, 'knownSeconds': str(known), 'symbols': unknown,
              'oneSecondMemberSeconds': str(known+sum(unknown.values()))}, 'Independent ledger')
        masses.append(mass); totals.append(score)
        knowns.append(_product(mass, (known, known)))
        members.append(_product(mass, (known+sum(unknown.values()),)*2))
        for name, count in unknown.items():
            symbols.setdefault(name, []).append(_product(mass, (F(count), F(count))))
    for key, value in [('reportMassInterval', _sum(masses)), ('expectedGPAInterval', _sum(totals)),
                       ('expectedKnownSecondsInterval', _sum(knowns)),
                       ('expectedMemberSecondsInterval', _sum(members))]:
        _contains(result[key], value, key)
    _need(set(result['expectedSymbolCountsIntervals']) == set(symbols), 'Symbol roster')
    for key, vals in symbols.items():
        _contains(result['expectedSymbolCountsIntervals'][key], _sum(vals), key)
    return {'status': 'PASS_INDEPENDENT_INTERVAL_CONTAINMENT', 'reports': 100,
            'scope': 'independent real-exp enclosure; not historical parity or source64 execution'}
