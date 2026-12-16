"""Reopen F3 pair evidence and independently reconstruct shard bounds."""
from fractions import Fraction as F
import hashlib
import json


def _sum(a, b):
    return a[0]+b[0], a[1]+b[1]


def _product(a, b):
    values = [x*y for x in a for y in b]
    return min(values), max(values)


def receive(two, one, slot, first, path, producer, check_g, payoff):
    if slot not in (0, 1) or two['firstReport'] != first or one['firstReport'] is not None:
        raise ValueError('Invalid shard identity')
    a, b = (two, one) if slot == 0 else (one, two)
    da, db = 1 << a['denominatorExponent'], 1 << b['denominatorExponent']
    totals = {k: (F(), F()) for k in ('resolvedMass', 'weightedGPA', 'unknownG',
                                      'weightedGKnownSeconds', 'weightedGOneSecondSeconds')}
    digest, count = hashlib.sha256(), 0
    with open(path, 'rb') as source:
        for left in sorted(a['joint']):
            x = a['joint'][left]
            ma = (F(sum(v[0] for v in x.values()), da), F(sum(v[1] for v in x.values()), da))
            for right in sorted(b['joint']):
                raw = source.readline()
                if not raw or not raw.endswith(b'\n'):
                    raise ValueError('Missing pair evidence')
                digest.update(raw)
                item = json.loads(raw)
                if item.get('display') != [left, right]:
                    raise ValueError('Pair identity mismatch')
                y = b['joint'][right]
                mb = (F(sum(v[0] for v in y.values()), db), F(sum(v[1] for v in y.values()), db))
                mass = _product(ma, mb)
                record = check_g(left, right, item['evidence'])
                target = record['index']
                if target != item['evidence']['index']:
                    raise ValueError('G target mismatch')
                if target is None:
                    totals['unknownG'] = _sum(totals['unknownG'], mass)
                else:
                    if type(target) is not int or not 0 <= target <= 1000:
                        raise ValueError('Invalid target')
                    ledger = record['ledger']
                    if ledger.get('pathStatus') != 'complete-actor-path':
                        raise ValueError('Incomplete G trace')
                    known, grant = F(ledger['knownSeconds']), F(ledger['oneSecondMemberSeconds'])
                    if not 0 <= known <= grant:
                        raise ValueError('Invalid G costs')
                    ua = ub = (F(), F())
                    for n, value in x.items():
                        ua = _sum(ua, _product((F(value[0], da), F(value[1], da)), payoff(0, n, target)))
                    for n, value in y.items():
                        ub = _sum(ub, _product((F(value[0], db), F(value[1], db)), payoff(1, n, 1000-target)))
                    totals['resolvedMass'] = _sum(totals['resolvedMass'], mass)
                    totals['weightedGPA'] = _sum(totals['weightedGPA'], _sum(_product(ua, mb), _product(ma, ub)))
                    totals['weightedGKnownSeconds'] = _sum(totals['weightedGKnownSeconds'], _product(mass, (known, known)))
                    totals['weightedGOneSecondSeconds'] = _sum(totals['weightedGOneSecondSeconds'], _product(mass, (grant, grant)))
                count += 1
        if source.read(1):
            raise ValueError('Unexpected extra evidence')
    if digest.hexdigest() != producer['evidenceSHA256'] or count != producer['pairCount']:
        raise ValueError('Evidence bytes or count differ')
    for key, value in totals.items():
        bound = tuple(map(F, producer[key]))
        if not bound[0] <= value[0] <= value[1] <= bound[1]:
            raise ValueError('Directed partial does not enclose reader')
    def totals_for(value):
        scale = 1 << value['denominatorExponent']
        resolved = sum((F(v[1], scale) for row in value['joint'].values() for v in row.values()), F())
        return resolved, F(value['unknown'][1], scale)
    ar, au = totals_for(two)
    br, bu = totals_for(one)
    unknown = min((ar+au)*(br+bu), au*(br+bu)+ar*bu)
    if F(producer['displayUnknownUpper']) < unknown:
        raise ValueError('Display unknown understated')
    return {'status': 'PASS_PARTIAL', 'partials': totals, 'displayUnknownUpper': unknown,
            'scope': 'conditional on source and G admission; shared engine remains a common dependency'}
