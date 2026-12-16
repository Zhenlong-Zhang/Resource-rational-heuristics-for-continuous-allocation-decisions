"""One-question ideal G: source-bound one-report factors and reduction."""
from fractions import Fraction as F
from src.design_validation import f3_sides, f3_sides_reference
from src.design_validation.strategy_cards import external_bounds, external_reference


def _integer(pair, scale):
    values = [x*scale for x in pair]
    if any(x.denominator != 1 for x in values):
        raise ValueError('Expected dyadic endpoints')
    return tuple(int(x) for x in values)


def laws(root):
    priors = [external_bounds.prior(tuple(row)) for row in root['logsHex']]
    channel = external_bounds.channel(F(root['task']['report_width']))
    for outer, logs in zip(priors, root['logsHex']):
        for a, b in zip(outer, external_reference.root_law(tuple(logs))):
            if not a[0] <= b[0] <= b[1] <= a[1]:
                raise ValueError('Independent prior not enclosed')
    for outer, inner in zip(channel, external_reference.channel(F(root['task']['report_width']))):
        for a, b in zip(outer, inner):
            if not a[0] <= b[0] <= b[1] <= a[1]:
                raise ValueError('Independent channel not enclosed')
    scale = 1 << 160
    return ([{i+1: _integer(pair, scale) for i, pair in enumerate(p)} for p in priors],
            {i+1: {y+1: _integer(pair, scale) for y, pair in enumerate(row)}
             for i, row in enumerate(channel)})


def event(root, priors, channel, slot, report):
    if slot not in (0, 1) or type(report) is not int or not 1 <= report <= 100:
        raise ValueError('Invalid F1 slot/report')
    restricted = {n: {report: row[report]} for n, row in channel.items()}
    display = root['display']['singleReport'][slot][report-1]
    producer = f3_sides.side(priors[slot], restricted, [report], 1, lambda history: display)
    reader = f3_sides_reference.reconstruct(priors[slot], restricted, [report], 1, lambda history: display)
    f3_sides_reference.check(producer, reader)
    # The stream's firstReport field identifies this one-report F1 event.
    producer['firstReport'] = report
    other = {'joint': {root['display']['root'][1-slot]: priors[1-slot]}, 'unknown': (0, 0),
             'denominatorExponent': 160, 'firstReport': None}
    return producer, other


def reduce_events(events, legal_gpa):
    if len(events) != 200 or {(e['order'], e['firstReport']) for e in events} != {
            (slot, report) for slot in (0, 1) for report in range(1, 101)}:
        raise ValueError('Complete two-slot, 100-report F1 roster required')
    totals = {k: [F(), F()] for k in ('mass', 'gpa', 'known', 'illustrative')}
    unknown = F()
    for event in events:
        def pair(key):
            lo, hi = map(F, event[key])
            if lo > hi:
                raise ValueError('Reversed interval')
            return lo, hi
        mass, score, known, grant, lost = (pair(k) for k in ('resolvedMass', 'weightedGPA',
                                  'weightedGKnownSeconds', 'weightedGOneSecondSeconds', 'unknownG'))
        display_unknown = F(event['displayUnknownUpper'])
        if min(mass[0], known[0], grant[0], lost[0], display_unknown) < 0:
            raise ValueError('Negative mass or time')
        for i in (0, 1):
            totals['mass'][i] += mass[i]/2
            totals['gpa'][i] += score[i]/2
            totals['known'][i] += (known[i] + mass[i]*F(59, 10))/2
            totals['illustrative'][i] += (grant[i] + mass[i]*F(89, 10))/2
        unknown += (lost[1]+display_unknown)/2
    lo, hi = totals['mass']
    if lo > 1 or hi + unknown < 1:
        raise ValueError('Incomplete directed mass coverage')
    hi = min(F(1), hi)
    support = tuple(map(F, legal_gpa))
    if len(support) != 2 or support[0] > support[1]:
        raise ValueError('Invalid legal support')
    def normalize(values):
        if lo <= 0:
            return None
        candidates = [v / m for v in values for m in (lo, hi)]
        return list(map(str, (min(candidates), max(candidates))))
    lost = min(F(1), unknown)
    ideal = (max(support[0], totals['gpa'][0] + min(F(), lost*support[0])),
             min(support[1], totals['gpa'][1] + max(F(), lost*support[1])))
    if ideal[0] > ideal[1]:
        raise ValueError('Ideal completion conflicts with legal support')
    return {'schema': 'ideal-f1-conditional-root-v1', 'resolvedMass': list(map(str, (lo, hi))),
            'unknownUpper': str(lost), 'conditionalGPA': normalize(totals['gpa']),
            'conditionalKnownSeconds': normalize(totals['known']),
            'conditionalOneSecondSeconds': normalize(totals['illustrative']),
            'controllerCostGrant': {'knownSeconds': '59/10', 'oneSecondMemberSeconds': '89/10',
                                    'symbolicCounts': {'random_order_half': 1, 'store': 1, 'local_access': 1},
                                    'terminalResponseOwner': 'G'},
            'idealSuccessGPA': list(map(str, ideal)), 'actualSourceGPA': list(map(str, support)),
            'actualTimeUpper': None, 'sharedFailureUpper': '1', 'historyParity': False,
            'scope': 'fair one-question ideal success conditioned on locally certified paths; not human time'}
