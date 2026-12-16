"""Conservative fixed-alpha Holm decisions for synthetic power, not p values."""
from fractions import Fraction as F
from .synthetic_hypothesis_counts import CONDITIONS, ref

def holm_decisions(tests):
    passed=set()
    while len(passed)<len(tests):
        divisor=len(tests)-len(passed)
        a=F(1,20)/divisor
        new={k for k,test in tests.items() if test(a)}-passed
        if not new: break
        passed |= new
    return passed

def evaluate(data):
    rows=data['counts']; paired=data['paired']; targets=data['targets']
    totals={c:sum(rows[c].values()) for c in CONDITIONS}
    if not all(totals.values()): return {'H1':None,'H2':None,'H3':None}
    h1=max(ref.binomial_tail(rows[c][targets[c]],totals[c],F(1,7)) for c in CONDITIONS)
    h3=[]
    for c in CONDITIONS:
        q=paired[c]; n=sum(q.values()); d=q['target']+q['own']
        if not n or not d: h3=None; break
        h3.append(max(ref.binomial_tail(q['target'],n,F(1,7)),ref.binomial_tail(q['target'],d,F(1,2))))
    h3=max(h3) if h3 is not None else None
    unique=len(set(targets.values()))==len(CONDITIONS)
    unresolved=[False]
    def h2_at(a):
        if not unique: return False
        for c in CONDITIONS:
            for d in CONDITIONS:
                if d==c: continue
                lo=ref.cp_lower(rows[c][targets[c]],totals[c],a/2)
                hi=ref.cp_upper(rows[d][targets[c]],totals[d],a/2)
                if lo[0] <= hi[1]:
                    if lo[1] > hi[0]: unresolved[0]=True
                    return False
        return True
    # Every genuine Holm rejection is retained; unresolved numerical boundaries
    # are conservatively non-rejections, never positive evidence.
    passed=holm_decisions({'H1':lambda a:h1<a,'H2':h2_at,'H3':lambda a:h3 is not None and h3<a})
    return {'H1':'H1' in passed,'H2':('H2' in passed) if unique else None,'H3':('H3' in passed) if h3 is not None else None,'boundary_unresolved':unresolved[0]}
