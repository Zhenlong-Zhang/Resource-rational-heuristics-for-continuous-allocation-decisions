"""One ideal F3 first-report shard, retaining directed unknown mass."""
from fractions import Fraction as F
import hashlib
import json
import os
from . import f3_sides


def _add(a, b):
    return a[0] + b[0], a[1] + b[1]


def _mul(a, b):
    values = [x*y for x in a for y in b]
    return min(values), max(values)


def _encode(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [_encode(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in value.items()}
    return value


def produce(two, one, two_slot, first, evaluate, payoff, path):
    if two_slot not in (0, 1) or two['firstReport'] != first or one['firstReport'] is not None:
        raise ValueError('Invalid side or shard identity')
    a, b = (two, one) if two_slot == 0 else (one, two)
    da, db = 1 << a['denominatorExponent'], 1 << b['denominatorExponent']
    totals = {k: (F(), F()) for k in ('resolvedMass', 'weightedGPA', 'unknownG',
                                      'weightedGKnownSeconds', 'weightedGOneSecondSeconds')}
    digest, count = hashlib.sha256(), 0
    with open(path, 'xb') as output:
        for left in sorted(a['joint']):
            x = a['joint'][left]
            ma = (F(sum(v[0] for v in x.values()), da), F(sum(v[1] for v in x.values()), da))
            for right in sorted(b['joint']):
                y = b['joint'][right]
                mb = (F(sum(v[0] for v in y.values()), db), F(sum(v[1] for v in y.values()), db))
                mass = _mul(ma, mb)
                record = evaluate(left, right)
                j = record['index']
                if j is None:
                    totals['unknownG'] = _add(totals['unknownG'], mass)
                else:
                    if type(j) is not int or not 0 <= j <= 1000:
                        raise ValueError('Invalid certified G index')
                    ledger = record['ledger']
                    if ledger.get('pathStatus') != 'complete-actor-path':
                        raise ValueError('Incomplete G ledger')
                    known, illustrative = F(ledger['knownSeconds']), F(ledger['oneSecondMemberSeconds'])
                    if not 0 <= known <= illustrative:
                        raise ValueError('Invalid G cost grant')
                    ua = ub = (F(), F())
                    for n, bounds in x.items():
                        ua = _add(ua, _mul((F(bounds[0], da), F(bounds[1], da)), payoff(0, n, j)))
                    for n, bounds in y.items():
                        ub = _add(ub, _mul((F(bounds[0], db), F(bounds[1], db)), payoff(1, n, 1000-j)))
                    totals['resolvedMass'] = _add(totals['resolvedMass'], mass)
                    totals['weightedGPA'] = _add(totals['weightedGPA'], _add(_mul(ua, mb), _mul(ma, ub)))
                    totals['weightedGKnownSeconds'] = _add(totals['weightedGKnownSeconds'], _mul(mass, (known, known)))
                    totals['weightedGOneSecondSeconds'] = _add(totals['weightedGOneSecondSeconds'],
                                                                _mul(mass, (illustrative, illustrative)))
                line = (json.dumps(_encode({'display': [left, right], 'evidence': record}),
                                   sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
                output.write(line)
                digest.update(line)
                count += 1
        output.flush()
        os.fsync(output.fileno())
    return {'firstReport': first, 'twoSlot': two_slot, 'pairCount': count,
            'evidenceSHA256': digest.hexdigest(), 'displayUnknownUpper': f3_sides.unresolved_upper(two, one),
            **totals, 'scope': 'ideal local-path partial; source and independent reader required'}
