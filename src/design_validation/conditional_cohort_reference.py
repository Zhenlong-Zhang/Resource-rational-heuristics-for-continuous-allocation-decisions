"""Independent roster, directed-edge and guarantee-ranking reconstruction."""
from fractions import Fraction as F
from .conditional_control_reference import check


def verify(rows, roster, result):
    indexed = {r['setting_id']:r for r in rows}
    checked = {r['setting_id']:r for r in result['rows']}
    if len(indexed) != len(rows) or len(checked) != len(result['rows']) or set(indexed) != set(roster) or set(checked) != set(indexed):
        raise ValueError('Independent roster mismatch')
    eligible=[]
    for sid, row in indexed.items():
        for mode in ('joint','one_second'):
            observed=checked[sid]['modes'][mode]
            control=row['modes'].get(mode)
            if observed['state'] == 'UNKNOWN':
                if control and control.get('constraints') is not None:
                    edges=control['constraints']
                    expected={(c,w,r) for c,w in {'C1':'E','C2':'G','C3':'Q','C4':'L','C5':'F'}.items() for r in ('E','G','H','L','Q','F') if r!=w}
                    roster=[(e['condition'],e['winner'],e['rival']) for e in edges]
                    if len(roster)!=25 or set(roster)!=expected:
                        raise ValueError('Independent edge roster mismatch')
                    incomplete=any(e.get('state')!='COMPLETE' or e.get('gpaLower') is None or e.get('timeUpper') is None for e in edges)
                    if not incomplete:
                        left,right=F(0),F(1,100); lc=rc=True
                        for edge in edges:
                            a,b=F(edge['gpaLower']),F(edge['timeUpper'])
                            if not b and a<=0:
                                left,right=F(1),F(0); break
                            if b>0 and a/b<=right: right,rc=a/b,False
                            if b<0 and a/b>=left: left,lc=a/b,False
                        if left<right or left==right and lc and rc:
                            raise ValueError('Known candidate misclassified as unknown')
                continue
            if observed['state'] != 'CHECKED':
                raise ValueError('Unexpected candidate state')
            missing_baseline = mode == 'joint' and (control.get('baselineReachRight') is None or control.get('baselineGlobalMarginLower') is None or type(control.get('baselineReachOpen')) is not bool)
            if (observed.get('rankingEligibility') == 'UNKNOWN_MISSING_BASELINE') != missing_baseline:
                raise ValueError('Baseline uncertainty mismatch')
            check(control['constraints'],mode,{'region':observed['region'],'windowLower':observed['windowLower']})
        x=checked[sid]['modes']['joint']
        if x['state']!='CHECKED':
            continue
        c=row['modes']['joint']; reg=x['region']; a,b=F(reg['left']),F(reg['right']); anchor=F(1,10000)
        present=(a<anchor or a==anchor and reg['leftClosed']) and (anchor<b or anchor==b and reg['rightClosed'])
        if c.get('baselineReachRight') is None or c.get('baselineGlobalMarginLower') is None or type(c.get('baselineReachOpen')) is not bool:
            continue
        old=F(c['baselineReachRight']); bound=F(x['windowLower'])
        if not (present and (b>old or b==old and reg['rightClosed'] and c['baselineReachOpen']) and bound>0 and bound>F(c['baselineGlobalMarginLower'])):
            continue
        terms=[(F(e['gpaLower']),F(e['timeUpper'])) for e in c['constraints']]
        primary=min(a-p*b for a,b in terms for p in (anchor,F(1,1000)))
        at_anchor=min(a-anchor*b for a,b in terms)
        eligible.append((sid,b,reg['rightClosed'],bound,at_anchor,primary))
    primary=[x for x in eligible if x[5]>0]; pool=primary or eligible
    keys=[(x[5],) if primary else (x[1],x[2],x[3],x[4]) for x in pool]
    top=max(keys,default=None); leaders=sorted(x[0] for x,k in zip(pool,keys) if k==top)
    def preference(sid):
        values=tuple(F(x) for x in sid.split('|')[1:]); original=(F(20),F(18),F(6),F(1,2),F(170)); spans=(F(30),F(18),F(11),F(7,5),F(60))
        return (sum(a!=b for a,b in zip(values,original)),sum((abs(a-b)/s for a,b,s in zip(values,original,spans)),F()),values)
    if leaders!=result['coLeaders'] or (min(leaders,key=preference) if leaders else None)!=result['representative']:
        raise ValueError('Independent representative mismatch')
    expected_tiers=[{'rank':i,'members':sorted(row[0] for row,k in zip(pool,keys) if k==score)} for i,score in enumerate(sorted(set(keys),reverse=True),1)]
    if result['guaranteeTiers'] != expected_tiers:
        raise ValueError('Independent guarantee tiers mismatch')
    return 'PASS'
