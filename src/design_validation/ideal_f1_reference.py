"""Independent exact reduction for a checked ideal F1 event roster."""
from fractions import Fraction as F


def verify(events, output, legal_gpa):
    ids = {(e['order'], e['firstReport']) for e in events}
    if len(events) != 200 or ids != {(s, y) for s in (0, 1) for y in range(1, 101)}:
        raise ValueError('Incomplete F1 events')
    def bound(key):
        return tuple(sum((F(e[key][i]) for e in events), F())/2 for i in (0, 1))
    raw = bound('resolvedMass')
    unknown = sum((F(e['unknownG'][1]) + F(e['displayUnknownUpper']) for e in events), F())/2
    if raw[0] < 0 or raw[0] > 1 or raw[1] + unknown < 1:
        raise ValueError('Incomplete F1 mass')
    mass = (raw[0], min(F(1), raw[1]))
    def normalized(value):
        if mass[0] == 0:
            return None
        ratios = [v/m for v in value for m in mass]
        return list(map(str, (min(ratios), max(ratios))))
    def with_controller(key, cost):
        x = bound(key)
        return x[0] + raw[0]*cost, x[1] + raw[1]*cost
    score, support, lost = bound('weightedGPA'), tuple(map(F, legal_gpa)), min(F(1), unknown)
    ideal = (max(support[0], score[0] + min(F(), lost*support[0])),
             min(support[1], score[1] + max(F(), lost*support[1])))
    if (output['resolvedMass'] != list(map(str, mass)) or output['unknownUpper'] != str(lost) or
            output['conditionalGPA'] != normalized(score) or output['idealSuccessGPA'] != list(map(str, ideal)) or
            output['conditionalKnownSeconds'] != normalized(with_controller('weightedGKnownSeconds', F(59, 10))) or
            output['conditionalOneSecondSeconds'] != normalized(with_controller('weightedGOneSecondSeconds', F(89, 10))) or
            output['actualSourceGPA'] != list(map(str, support)) or output['actualTimeUpper'] is not None or
            output['sharedFailureUpper'] != '1' or output['controllerCostGrant'] !=
            {'knownSeconds': '59/10', 'oneSecondMemberSeconds': '89/10',
             'symbolicCounts': {'random_order_half': 1, 'store': 1, 'local_access': 1},
             'terminalResponseOwner': 'G'}):
        raise ValueError('Independent F1 reduction differs')
    return {'status': 'PASS', 'scope': 'independent exact conditional F1 reduction'}
