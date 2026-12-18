"""Rank a source-bound cohort of conditional strict-comparison guarantees."""
from fractions import Fraction as F
from .conditional_control import calculate


def change(setting):
    fields = setting.split('|')
    if len(fields) != 6 or fields[0] != 'C3':
        raise ValueError('Expected typed C3 setting')
    values = tuple(map(F, fields[1:]))
    original = (F(20), F(18), F(6), F(1,2), F(170))
    spans = (F(30), F(18), F(11), F(7,5), F(60))
    return (sum(a != b for a,b in zip(values,original)),
            sum((abs(a-b)/s for a,b,s in zip(values,original,spans)), F()), values)


def evaluate(rows, expected_ids):
    ids = [row['setting_id'] for row in rows]
    if not ids or len(ids) != len(set(ids)) or len(expected_ids) != len(set(expected_ids)) or set(ids) != set(expected_ids):
        raise ValueError('Complete caller-authenticated roster required')
    out, eligible = [], []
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
            if mode != 'joint' or region['state'] != 'CERTIFIED_REGION' or control.get('baselineReachRight') is None or control.get('baselineGlobalMarginLower') is None or type(control.get('baselineReachOpen')) is not bool:
                if mode == 'joint' and (control.get('baselineReachRight') is None or control.get('baselineGlobalMarginLower') is None or type(control.get('baselineReachOpen')) is not bool):
                    modes[mode]['rankingEligibility'] = 'UNKNOWN_MISSING_BASELINE'
                continue
            left,right=F(region['left']),F(region['right'])
            anchored=(left<anchor or left==anchor and region['leftClosed']) and (anchor<right or anchor==right and region['rightClosed'])
            reach=right>F(control['baselineReachRight']) or (right==F(control['baselineReachRight']) and region['rightClosed'] and control['baselineReachOpen'])
            lower=F(value['windowLower'])
            if anchored and reach and lower>0 and lower>F(control['baselineGlobalMarginLower']):
                edges=control['constraints']
                primary=min(F(e['gpaLower'])-p*F(e['timeUpper']) for e in edges for p in (anchor,F(1,1000)))
                at_anchor=min(F(e['gpaLower'])-anchor*F(e['timeUpper']) for e in edges)
                eligible.append((row['setting_id'],right,region['rightClosed'],lower,at_anchor,primary))
        out.append({'setting_id':row['setting_id'],'modes':modes})
    primary=[x for x in eligible if x[5]>0]
    pool=primary or eligible
    key=(lambda x:(x[5],)) if primary else (lambda x:(x[1],x[2],x[3],x[4]))
    best=max((key(x) for x in pool),default=None)
    leaders=sorted(x[0] for x in pool if key(x)==best) if best is not None else []
    selected=min(leaders,key=change) if leaders else None
    tiers=[{'rank':i,'members':sorted(x[0] for x in pool if key(x)==score)}
           for i,score in enumerate(sorted({key(x) for x in pool},reverse=True),1)]
    return {'rows':out,'coLeaders':leaders,'representative':selected,'guaranteeTiers':tiers,
            'scope':'conditional supplied comparisons; unknown alternatives remain possible'}
