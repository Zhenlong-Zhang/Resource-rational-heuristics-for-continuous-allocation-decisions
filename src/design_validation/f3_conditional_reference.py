"""Independent exact arithmetic check of the ideal F3 root reduction."""
from fractions import Fraction as F


def verify(shards, result, legal_gpa):
    indexed = {(s['order'], s['firstReport']): s for s in shards}
    if len(shards) != 200 or set(indexed) != {(o, y) for o in (0, 1) for y in range(1, 101)}:
        raise ValueError('Incomplete independent shard roster')
    def bounds(key):
        return tuple(sum((F(s[key][i]) for s in indexed.values()), F()) / 2 for i in (0, 1))
    mass = bounds('resolvedMass')
    upper_unknown = sum((F(s['unknownG'][1]) + F(s['displayUnknownUpper']) for s in indexed.values()), F()) / 2
    if mass[0] < 0 or mass[0] > 1 or mass[1] + upper_unknown < 1:
        raise ValueError('Independent mass coverage')
    raw_mass = mass
    mass = mass[0], min(F(1), mass[1])
    def normalized(values):
        if mass[0] == 0:
            return None
        values = [v / m for v in values for m in mass]
        return [str(min(values)), str(max(values))]
    def with_controller(key, cost):
        total = bounds(key)
        return total[0] + raw_mass[0]*cost, total[1] + raw_mass[1]*cost
    score, support, lost = bounds('weightedGPA'), tuple(map(F, legal_gpa)), min(F(1), upper_unknown)
    ideal = (max(support[0], score[0] + min(F(), lost*support[0])),
             min(support[1], score[1] + max(F(), lost*support[1])))
    if (result['resolvedMass'] != list(map(str, mass)) or result['unknownUpper'] != str(min(F(1), upper_unknown)) or
            result['conditionalGPA'] != normalized(bounds('weightedGPA')) or
            result['conditionalKnownSeconds'] != normalized(with_controller('weightedGKnownSeconds', F(157, 10))) or
            result['conditionalOneSecondSeconds'] != normalized(with_controller('weightedGOneSecondSeconds', F(227, 10))) or
            result['idealSuccessGPA'] != list(map(str, ideal)) or
            result['actualSourceGPA'] != list(map(str, map(F, legal_gpa))) or
            result['actualTimeUpper'] is not None or result['sharedFailureUpper'] != '1'):
        raise ValueError('Independent conditional reduction mismatch')
    return {'status': 'PASS', 'scope': 'exact root arithmetic on independently checked shards'}
