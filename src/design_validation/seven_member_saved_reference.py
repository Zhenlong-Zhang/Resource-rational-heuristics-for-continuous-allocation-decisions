"""Independent arithmetic reader for supplied seven-member assertions.

This verifies neither scientific provenance nor the upstream certificates.
"""
from fractions import Fraction as Q

MEMBERS = ('E', 'G', 'H', 'L', 'Q', 'N')
ALIAS = {'C1': 'G', 'C2': 'G', 'C4': 'L'}
BOUND = {'C3': ('E', 'continuous_u_c3_e_minus_a_partial_event'),
         'C5': ('N', 'continuous_u_c5_n_minus_a_partial_event')}


def _require(ok):
    if not ok:
        raise ValueError('Invalid conditional input or result')


def _object(obj, keys):
    _require(type(obj) is dict and set(obj) == set(keys))


def _q(value):
    _require(type(value) is str)
    try:
        return Q(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError('Invalid exact rational') from exc


def _bounds(value):
    _require(type(value) is list and len(value) == 2)
    a, b = _q(value[0]), _q(value[1])
    _require(a <= b)
    return a, b


def _root(value):
    _require(type(value) is list and len(value) == 2 and all(type(x) is int for x in value))
    return tuple(value)


def verify(data, result):
    """Recompute all comparisons independently; raise ValueError on mismatch."""
    _object(data, ('schema', 'rho', 'units', 'identity', 'conditions'))
    _require(data['schema'] == 'seven-member-conditional-input-v1')
    _require(data['units'] == {'gap': 'gpa', 'time': 'seconds', 'rho': 'gpa_per_second', 'grant': 'one_second_member'})
    _require(data['identity'] == {'sixCardLaw': 'accepted_saved_450', 'c4Bridge': 'same_law_not_bytewise',
                                  'c3Bound': 'accepted_139_continuous_u', 'c5Bound': 'accepted_141_continuous_u'})
    price = _q(data['rho'])
    _require(price == Q.from_float(.001))
    _object(data['conditions'], ('C1', 'C2', 'C3', 'C4', 'C5'))
    expected_result = {}
    all_roots = {(v, m) for v in range(9) for m in range(1, 11)}
    for condition, source in data['conditions'].items():
        _object(source, ('roots', 'rootDigests', 'pairs', 'alias', 'adaptiveBound'))
        _require(type(source['roots']) is list and len(source['roots']) == 90)
        _require(set(map(_root, source['roots'])) == all_roots)
        _require(type(source['rootDigests']) is list and len(source['rootDigests']) == 90)
        hashed_roots = set()
        for entry in source['rootDigests']:
            _object(entry, ('root', 'sha256'))
            key = _root(entry['root'])
            _require(key in all_roots and key not in hashed_roots)
            digest = entry['sha256']
            _require(type(digest) is str and len(digest) == 64 and all(x in '0123456789abcdef' for x in digest))
            hashed_roots.add(key)
        _require(type(source['pairs']) is list)
        pairs = {}
        for row in source['pairs']:
            _object(row, ('first', 'second', 'gapInterval', 'timeInterval'))
            key = row['first'], row['second']
            _require(key[0] in MEMBERS and key[1] in MEMBERS and key[0] != key[1] and key not in pairs)
            pairs[key] = (_bounds(row['gapInterval']), _bounds(row['timeInterval']))
        _require(set(pairs) == {(a, b) for a in MEMBERS for b in MEMBERS if a != b})
        for (a, b), (gap, time) in pairs.items():
            rg, rt = pairs[b, a]
            _require(max(gap[0], -rg[1]) <= min(gap[1], -rg[0]))
            _require(max(time[0], -rt[1]) <= min(time[1], -rt[0]))
        strict = []
        for a in MEMBERS:
            if all(pairs[a, b][0][0] > price * pairs[a, b][1][1] for b in MEMBERS if b != a):
                strict.append(a)
        _require(len(strict) == 1)
        six = strict[0]
        comparisons = dict.fromkeys(MEMBERS)
        winner = None
        if condition in ALIAS:
            a = source['alias']
            _object(a, ('card', 'sameRootBudgetLaw', 'timeSeconds', 'tariffSeconds', 'rootTargets'))
            _require(a['card'] == ALIAS[condition] and a['sameRootBudgetLaw'] is True and source['adaptiveBound'] is None)
            _require(_q(a['tariffSeconds']) == Q(273, 20))
            seconds = _q(a['timeSeconds'])
            _require(seconds >= 0 and type(a['rootTargets']) is list and len(a['rootTargets']) == 90)
            seen = set()
            for row in a['rootTargets']:
                _object(row, ('root', 'adaptiveTarget', 'aliasTarget', 'questions'))
                root = _root(row['root'])
                _require(root in all_roots and root not in seen)
                seen.add(root)
                _require(type(row['adaptiveTarget']) is int and 0 <= row['adaptiveTarget'] <= 1000 and type(row['aliasTarget']) is int and row['aliasTarget'] == row['adaptiveTarget'])
                _require(type(row['questions']) is list and len(row['questions']) == 2 and all(type(x) is int and x == 0 for x in row['questions']))
            for b in MEMBERS:
                (gl, gh), (tl, th) = ((Q(0), Q(0)), (Q(0), Q(0))) if b == a['card'] else pairs[a['card'], b]
                offset = price * (seconds - Q(273, 20))
                lo, hi = gl - price * th + offset, gh - price * tl + offset
                comparisons[b] = {'aMinusOtherInterval': [str(lo), str(hi)], 'otherMinusALower': str(-hi)}
            if all(_q(comparisons[b]['aMinusOtherInterval'][0]) > 0 for b in MEMBERS):
                winner = 'A'
            elif _q(comparisons[six]['otherMinusALower']) > 0:
                winner = six
        else:
            _require(source['alias'] is None)
            bound = source['adaptiveBound']
            _object(bound, ('comparator', 'lower', 'rho', 'scope'))
            card, scope = BOUND[condition]
            _require(bound['comparator'] == card and bound['scope'] == scope and _q(bound['rho']) == price)
            lower = _q(bound['lower'])
            comparisons[card] = {'aMinusOtherInterval': None, 'otherMinusALower': str(lower)}
            if six == card and lower > 0:
                winner = six
        expected_result[condition] = {'sixWinner': six, 'adaptiveAlias': ALIAS.get(condition), 'adaptiveComparisons': comparisons, 'winner': winner, 'status': 'STRICT_WINNER' if winner else 'UNRESOLVED'}
    _require(result == {'schema': 'seven-member-conditional-result-v1', 'rho': str(price), 'scope': 'conditional on supplied inputs; upstream evidence not verified', 'conditions': expected_result})
    return True
