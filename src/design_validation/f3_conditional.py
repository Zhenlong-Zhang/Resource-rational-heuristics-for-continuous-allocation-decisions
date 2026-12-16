"""Conditional ideal F3 reduction; not a source-authentication mechanism."""
from fractions import Fraction as F


def _interval(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError('Interval required')
    lo, hi = map(F, value)
    if lo > hi:
        raise ValueError('Reversed interval')
    return lo, hi


def reduce_shards(shards, independently_checked, legal_gpa):
    """Combine exactly 200 checked shards; caller authenticates inputs and checks.

    Shared event success is stipulated for the ideal member. The actual-source
    shared-failure bound remains one; no finite actual time upper is inferred.
    """
    if len(shards) != 200:
        raise ValueError('Complete 200-shard root required')
    indexed = {}
    for shard in shards:
        key = (shard['order'], shard['firstReport'])
        if key in indexed or key not in {(o, y) for o in (0, 1) for y in range(1, 101)}:
            raise ValueError('Duplicate or invalid shard')
        if not independently_checked(shard):
            raise ValueError('Unverified shard')
        indexed[key] = shard
    support = _interval(legal_gpa)
    totals = {key: [F(), F()] for key in ('mass', 'gpa', 'known', 'illustrative')}
    unknown = F()
    for shard in indexed.values():
        mass = _interval(shard['resolvedMass'])
        score = _interval(shard['weightedGPA'])
        known = _interval(shard['weightedGKnownSeconds'])
        illustrative = _interval(shard['weightedGOneSecondSeconds'])
        lost_g = _interval(shard['unknownG'])
        lost_display = F(shard['displayUnknownUpper'])
        if min(mass[0], known[0], illustrative[0], lost_g[0], lost_display) < 0:
            raise ValueError('Negative mass or time')
        for i in (0, 1):
            totals['mass'][i] += mass[i] / 2
            totals['gpa'][i] += score[i] / 2
            # Successful controller grant is added once; G owns final response.
            totals['known'][i] += (known[i] + mass[i] * F(157, 10)) / 2
            totals['illustrative'][i] += (illustrative[i] + mass[i] * F(227, 10)) / 2
        unknown += (lost_g[1] + lost_display) / 2
    lo, hi = totals['mass']
    if lo > 1 or hi + unknown < 1:
        raise ValueError('Insufficient mass coverage')
    hi = min(F(1), hi)
    def conditional(value):
        if lo <= 0:
            return None
        candidates = [v / m for v in value for m in (lo, hi)]
        return [str(min(candidates)), str(max(candidates))]
    def encode(value):
        return [str(value[0]), str(value[1])]
    bounded_unknown = min(F(1), unknown)
    ideal = (max(support[0], totals['gpa'][0] + min(F(), bounded_unknown * support[0])),
             min(support[1], totals['gpa'][1] + max(F(), bounded_unknown * support[1])))
    if ideal[0] > ideal[1]:
        raise ValueError('Ideal completion conflicts with legal support')
    return {'schema': 'ideal-f3-conditional-root-v1', 'resolvedMass': encode((lo, hi)),
            'unknownUpper': str(bounded_unknown), 'conditionalGPA': conditional(totals['gpa']),
            'conditionalKnownSeconds': conditional(totals['known']),
            'conditionalOneSecondSeconds': conditional(totals['illustrative']),
            'idealSuccessGPA': encode(ideal),
            'actualSourceGPA': encode(support), 'actualTimeUpper': None,
            'sharedFailureUpper': '1', 'historyParity': False,
            'scope': 'ideal shared-event success conditioned on locally certified paths; not human time'}
