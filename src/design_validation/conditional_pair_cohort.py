"""Rank a source-bound cohort of conditional strict-comparison guarantees."""
from fractions import Fraction as F
from .conditional_control import calculate


def change(setting):
    parts = setting.split('||')
    if len(parts)!=2:
        raise ValueError('Expected C2 and C3 identities')
    first,second=(part.split('|') for part in parts)
    if len(first)!=6 or len(second)!=6 or first[0]!='C2' or second[0]!='C3':
        raise ValueError('Expected typed C2 and C3 settings')
    values = tuple(map(F, first[1:]+second[1:]))
    original = (F(30),F(2),F(6),F(6,5),F(150),F(20),F(18),F(6),F(1,2),F(170))
    spans = (F(40),F(3),F(8),F(3,2),F(45),F(30),F(18),F(11),F(7,5),F(60))
    return (sum(a != b for a,b in zip(values,original)),
            sum((abs(a-b)/s for a,b,s in zip(values,original,spans)), F()), values)


def evaluate(rows, expected_ids):
    ids = [row['setting_id'] for row in rows]
    if not ids or len(ids) != len(set(ids)) or len(expected_ids) != len(set(expected_ids)) or set(ids) != set(expected_ids):
        raise ValueError('Complete caller-authenticated roster required')
    for sid in ids:
        change(sid)
    if len({change(sid)[2] for sid in ids}) != len(ids):
        raise ValueError('Duplicate numeric pair identity')
    out, eligible, one_second = [], [], []
    anchor = F(1,10000)
    for row in rows:
        modes = {}
        for mode in ('joint','one_second'):
            control = row['modes'].get(mode)
            if control and control.get('constraints') is not None:
                from .conditional_control import CONDITIONS, CARDS, WINNERS
                roster=[(e['condition'],e['winner'],e['rival']) for e in control['constraints']]
                expected={(c,WINNERS[c],r) for c in CONDITIONS for r in CARDS if r!=WINNERS[c]}
                if len(roster)!=25 or set(roster)!=expected:
                    raise ValueError('Incomplete or duplicate directed edge roster')
            if not control or control.get('constraints') is None or any(e.get('state') != 'COMPLETE' or e.get('gpaLower') is None or e.get('timeUpper') is None for e in control['constraints']):
                modes[mode] = {'state':'UNKNOWN'}
                continue
            value = calculate(control['constraints'], mode)
            region = value['region']
            if region['state'] != 'CERTIFIED_REGION':
                modes[mode] = {'state':'UNKNOWN', 'reason':'NO_SUFFICIENT_CERTIFICATE'}
                continue
            modes[mode] = {'state':'CHECKED', **value}
            if mode == 'one_second':
                a,b=F(region['left']),F(region['right'])
                present=(a<anchor or a==anchor and region['leftClosed']) and (anchor<b or anchor==b and region['rightClosed'])
                if present:
                    start=min(F(e['gpaLower'])-anchor*F(e['timeUpper']) for e in control['constraints'])
                    one_second.append((row['setting_id'],b,region['rightClosed'],F(value['windowLower']),start))
            if mode != 'joint' or region['state'] != 'CERTIFIED_REGION':
                continue
            left,right=F(region['left']),F(region['right'])
            anchored=(left<anchor or left==anchor and region['leftClosed']) and (anchor<right or anchor==right and region['rightClosed'])
            lower=F(value['windowLower'])
            modes[mode]['baselineImprovement'] = 'UNKNOWN' if control.get('baselineReachRight') is None or control.get('baselineGlobalMarginLower') is None or type(control.get('baselineReachOpen')) is not bool else 'NOT_EVALUATED'
            if anchored:
                edges=control['constraints']
                primary=min(F(e['gpaLower'])-p*F(e['timeUpper']) for e in edges for p in (anchor,F(1,1000)))
                at_anchor=min(F(e['gpaLower'])-anchor*F(e['timeUpper']) for e in edges)
                eligible.append((row['setting_id'],right,region['rightClosed'],lower,at_anchor,primary))
        out.append({'setting_id':row['setting_id'],'modes':modes})
    primary=[x for x in eligible if x[5]>0 and (x[1]>F(1,1000) or x[1]==F(1,1000) and x[2])]
    pool=primary or eligible
    key=(lambda x:(x[5],)) if primary else (lambda x:(x[1],x[2],x[3],x[4]))
    best=max((key(x) for x in pool),default=None)
    leaders=sorted(x[0] for x in pool if key(x)==best) if best is not None else []
    selected=min(leaders,key=change) if leaders else None
    one_key=lambda x:(x[1],x[2],x[3],x[4])
    one_best=max((one_key(x) for x in one_second),default=None)
    one_leaders=sorted(x[0] for x in one_second if one_key(x)==one_best) if one_best is not None else []
    tiers=[{'rank':i,'members':sorted(x[0] for x in pool if key(x)==score)}
           for i,score in enumerate(sorted({key(x) for x in pool},reverse=True),1)]
    return {'rows':out,'coLeaders':leaders,'representative':selected,'guaranteeTiers':tiers,
            'oneSecondFrontier': {'coLeaders':one_leaders,'representative':min(one_leaders,key=change) if one_leaders else None},
            'rankingScope':'CERTIFIED_SUBSET_ONLY_UNKNOWN_COMPETITORS_MAY_REMAIN',
            'scope':'conditional supplied comparisons; unknown alternatives remain possible'}
