"""Five target-specific H2 IUT/Holm, for generated count tables only."""
from fractions import Fraction as F
from functools import lru_cache
from .synthetic_hypothesis_counts import CONDITIONS, CARDS, ref
from .synthetic_hypothesis_thresholds import holm_decisions

TARGETS=dict(zip(CONDITIONS,('E','G','Q','L','N')))

@lru_cache(maxsize=2048)
def component(xp,np,xm,nm,alpha):
    lower=ref.cp_lower(xp,np,alpha/2)
    upper=ref.cp_upper(xm,nm,alpha/2)
    if lower[0]>upper[1]: return 'pass'
    if lower[1]<=upper[0]: return 'fail'
    return 'unresolved'

def evaluate(rows):
    ref.require(set(rows)==set(CONDITIONS),'five conditions required')
    for row in rows.values():
        ref.require(set(row)==set(CARDS)|{'other_valid'},'roster required')
        ref.require(all(type(v) is int and v>=0 for v in row.values()),'nonnegative integers required')
    n={c:sum(rows[c].values()) for c in CONDITIONS}
    if any(n[c]==0 for c in CONDITIONS):
        return {'decisions':{c:None for c in CONDITIONS},'unresolved':False}
    seen_unresolved=[False]
    def test(c,alpha):
        states=[component(rows[c][TARGETS[c]],n[c],rows[d][TARGETS[c]],n[d],alpha) for d in CONDITIONS if d!=c]
        if 'unresolved' in states: seen_unresolved[0]=True
        return all(s=='pass' for s in states)
    passed=holm_decisions({c:(lambda alpha,c=c:test(c,alpha)) for c in CONDITIONS})
    return {'decisions':{c:c in passed for c in CONDITIONS},'unresolved':seen_unresolved[0]}
