"""Conditional seven-member reduction of externally supplied scientific intervals.

Pairs are directed first minus second, at zero price; time is first minus
second in seconds. Inputs are assertions, not authenticated evidence.
"""
from fractions import Fraction

CARDS = ('E', 'G', 'H', 'L', 'Q', 'N')
CONDITIONS = ('C1', 'C2', 'C3', 'C4', 'C5')
ALIASES = {'C1': 'G', 'C2': 'G', 'C4': 'L'}
COMPARATORS = {'C3': 'E', 'C5': 'N'}
TARIFF = Fraction(273, 20)


def _number(value):
    if type(value) is not str:
        raise ValueError('Exact rational strings required')
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError('Invalid rational') from exc


def _interval(value):
    if type(value) is not list or len(value) != 2:
        raise ValueError('Two interval endpoints required')
    lo, hi = map(_number, value)
    if lo > hi:
        raise ValueError('Reversed interval')
    return lo, hi


def _fields(value, names):
    if type(value) is not dict or set(value) != set(names):
        raise ValueError('Unexpected or missing fields')


def calculate(data):
    """Return conditional strict conclusions; never authenticate inputs."""
    _fields(data, ('schema', 'rho', 'units', 'identity', 'conditions'))
    if data['schema'] != 'seven-member-conditional-input-v1' or data['units'] != {'gap': 'gpa', 'time': 'seconds', 'rho': 'gpa_per_second', 'grant': 'one_second_member'}:
        raise ValueError('Schema or units')
    if data['identity'] != {'sixCardLaw': 'accepted_saved_450', 'c4Bridge': 'same_law_not_bytewise',
                            'c3Bound': 'accepted_139_continuous_u', 'c5Bound': 'accepted_141_continuous_u'}:
        raise ValueError('Scientific identity or certificate version')
    rho = _number(data['rho'])
    if rho != Fraction.from_float(.001):
        raise ValueError('Price must be exact binary64 0.001')
    _fields(data['conditions'], CONDITIONS)
    output = {}
    for condition in CONDITIONS:
        source = data['conditions'][condition]
        _fields(source, ('roots', 'rootDigests', 'pairs', 'alias', 'adaptiveBound'))
        expected_roots = {(v, m) for v in range(9) for m in range(1, 11)}
        if type(source['roots']) is not list or any(type(r) is not list or len(r) != 2 or any(type(x) is not int for x in r) for r in source['roots']):
            raise ValueError('Invalid root IDs')
        roots = [tuple(r) for r in source['roots']]
        if len(roots) != 90 or set(roots) != expected_roots:
            raise ValueError('Exact 90 root roster required')
        digests = source['rootDigests']
        if type(digests) is not list or len(digests) != 90:
            raise ValueError('90 scientific root identities required')
        found = set()
        for item in digests:
            _fields(item, ('root', 'sha256'))
            root, digest = item['root'], item['sha256']
            if type(root) is not list or len(root) != 2 or any(type(x) is not int for x in root) or tuple(root) not in expected_roots or tuple(root) in found:
                raise ValueError('Invalid scientific root identity')
            if type(digest) is not str or len(digest) != 64 or any(x not in '0123456789abcdef' for x in digest):
                raise ValueError('Invalid scientific root digest')
            found.add(tuple(root))
        if type(source['pairs']) is not list:
            raise ValueError('Pairs must be a list')
        pairs = {}
        for pair in source['pairs']:
            _fields(pair, ('first', 'second', 'gapInterval', 'timeInterval'))
            key = pair['first'], pair['second']
            if key[0] not in CARDS or key[1] not in CARDS or key[0] == key[1] or key in pairs:
                raise ValueError('Invalid or duplicate pair')
            pairs[key] = (_interval(pair['gapInterval']), _interval(pair['timeInterval']))
        if set(pairs) != {(a, b) for a in CARDS for b in CARDS if a != b}:
            raise ValueError('Complete directed pair roster required')
        for (a, b), (gap, time) in pairs.items():
            reverse_gap, reverse_time = pairs[b, a]
            if gap != (-reverse_gap[1], -reverse_gap[0]) or time != (-reverse_time[1], -reverse_time[0]):
                raise ValueError('Directed pair intervals disagree')
        for (a, b), (gap, time) in pairs.items():
            reverse_gap, reverse_time = pairs[b, a]
            if gap[0] > -reverse_gap[0] or -reverse_gap[1] > gap[1] or time[0] > -reverse_time[0] or -reverse_time[1] > time[1]:
                raise ValueError('Incompatible reverse directed intervals')
        def net(key):
            (gl, gh), (tl, th) = pairs[key]
            return gl - rho * th, gh - rho * tl
        winners = [a for a in CARDS if all(net((a, b))[0] > 0 for b in CARDS if b != a)]
        if len(winners) != 1:
            raise ValueError('Unique strictly certified six-member winner required')
        six = winners[0]
        comparisons = {card: None for card in CARDS}
        winner = None
        if condition in ALIASES:
            alias = source['alias']
            _fields(alias, ('card', 'sameRootBudgetLaw', 'timeSeconds', 'tariffSeconds', 'rootTargets'))
            if alias['card'] != ALIASES[condition] or alias['sameRootBudgetLaw'] is not True or _number(alias['tariffSeconds']) != TARIFF or source['adaptiveBound'] is not None:
                raise ValueError('Alias premise or tariff')
            rows = alias['rootTargets']
            if type(rows) is not list or len(rows) != 90:
                raise ValueError('90 alias target assertions required')
            seen = set()
            for row in rows:
                _fields(row, ('root', 'adaptiveTarget', 'aliasTarget', 'questions'))
                root = row['root']
                if type(root) is not list or len(root) != 2 or any(type(x) is not int for x in root) or tuple(root) not in expected_roots or tuple(root) in seen:
                    raise ValueError('Invalid alias root')
                seen.add(tuple(root))
                if type(row['adaptiveTarget']) is not int or not 0 <= row['adaptiveTarget'] <= 1000 or type(row['aliasTarget']) is not int or row['adaptiveTarget'] != row['aliasTarget'] or row['questions'] != [0, 0] or any(type(x) is not int for x in row['questions']):
                    raise ValueError('Invalid zero-question same-target assertion')
            time = _number(alias['timeSeconds'])
            if time < 0:
                raise ValueError('Negative alias time')
            for other in CARDS:
                if other == alias['card']:
                    gl = gh = tl = th = Fraction(0)
                else:
                    (gl, gh), (tl, th) = pairs[alias['card'], other]
                lo = gl - rho * (th + TARIFF - time)
                hi = gh - rho * (tl + TARIFF - time)
                comparisons[other] = {'aMinusOtherInterval': [str(lo), str(hi)], 'otherMinusALower': str(-hi)}
            if all(_number(comparisons[k]['aMinusOtherInterval'][0]) > 0 for k in CARDS):
                winner = 'A'
            elif _number(comparisons[six]['otherMinusALower']) > 0:
                winner = six
        else:
            if source['alias'] is not None:
                raise ValueError('Unexpected alias')
            bound = source['adaptiveBound']
            _fields(bound, ('comparator', 'lower', 'rho', 'scope'))
            scopes = {'C3': 'continuous_u_c3_e_minus_a_partial_event', 'C5': 'continuous_u_c5_n_minus_a_partial_event'}
            if bound['comparator'] != COMPARATORS[condition] or _number(bound['rho']) != rho or bound['scope'] != scopes[condition]:
                raise ValueError('Bound comparator, price or scope')
            lower = _number(bound['lower'])
            comparisons[bound['comparator']] = {'aMinusOtherInterval': None, 'otherMinusALower': str(lower)}
            if six == bound['comparator'] and lower > 0:
                winner = six
        output[condition] = {'sixWinner': six, 'adaptiveAlias': ALIASES.get(condition), 'adaptiveComparisons': comparisons, 'winner': winner, 'status': 'STRICT_WINNER' if winner else 'UNRESOLVED'}
    return {'schema': 'seven-member-conditional-result-v1', 'rho': str(rho), 'scope': 'conditional on supplied inputs; upstream evidence not verified', 'conditions': output}
