"""Synthetic aggregate-count inference; no participant-data interface."""
from fractions import Fraction as F
from functools import lru_cache
import hashlib
from pathlib import Path
from .synthetic_binomial import tail

CONDITIONS=('C1','C2','C3','C4','C5')
CARDS=('E','G','H','L','Q','F')
MENU=CARDS+('Other',)
TARGETS=dict(zip(CONDITIONS,('E','G','Q','L','F')))
CLAIMS=('H1','H2_C1','H2_C2','H2_C3','H2_C4','H2_C5','H3')
FLOW=('assigned','wisdom_skip','self_missing','self_other','self_blank_other','self_skip','withdrawn','self_target','mismatch')

@lru_cache(maxsize=4096,typed=True)
def cp_lower_exact(x,n,error):
 if type(x)!=int or type(n)!=int or not 0<=x<=n or n==0 or not 0<error<1:raise ValueError('CP domain')
 if x==0:return F(0),F(0)
 lo,hi=F(0),F(1)
 for _ in range(42):
  mid=(lo+hi)/2;v=tail(x,n,mid)
  if v==error:return mid,mid
  if v<error:lo=mid
  else:hi=mid
 return lo,hi

def cp_upper_exact(x,n,error):
 if type(x)!=int or type(n)!=int or not 0<=x<=n or n==0 or not 0<error<1:raise ValueError('CP domain')
 lo,hi=cp_lower_exact(n-x,n,error)
 return 1-hi,1-lo

def validate(data):
 if len(set(TARGETS.values()))!=len(CONDITIONS):raise ValueError('duplicate target outside fixed synthetic roster')
 if not isinstance(data,dict) or set(data)!={'origin','counts','paired','flow'} or data['origin']!='fixed_synthetic_only':raise ValueError('synthetic schema')
 if any(set(data[k])!=set(CONDITIONS) for k in ('counts','paired','flow')):raise ValueError('condition roster')
 for c in CONDITIONS:
  row=data['counts'][c];paired=data['paired'][c];flow=data['flow'][c]
  if set(row)!=set(MENU) or set(paired)!={'target','own','other'} or set(flow)!=set(FLOW):raise ValueError('fields')
  if any(type(v)!=int or v<0 for d in (row,paired,flow) for v in d.values()):raise ValueError('nonnegative integers')
  if flow['withdrawn']!=0:raise ValueError('withdrawn observations must not enter wisdom denominator')
  n=sum(row.values());sub=sum(paired.values())
  if flow['assigned']!=n+flow['wisdom_skip'] or n!=sum(flow[k] for k in ('self_missing','self_other','self_blank_other','self_skip','withdrawn','self_target','mismatch')) or sub!=flow['mismatch']:raise ValueError('flow partition')
  if paired['target']>row[TARGETS[c]] or paired['own']+paired['other']>n-row[TARGETS[c]]:raise ValueError('subgroup counts')

@lru_cache(maxsize=4096,typed=True)
def cp_comparison(x,n,y,m,alpha):
 # Strict exact tails certify the SAME 42-bit endpoint ordering as the
 # received CP routine. Inconclusive/equal cases fall through unchanged.
 if any(type(v)!=int for v in (x,n,y,m)) or n<=0 or m<=0 or not 0<=x<=n or not 0<=y<=m or not 0<alpha<1:raise ValueError('CP comparison domain')
 if x==0 or y==m:return 'fail'
 step=F(1,1<<42);mid=(F(x,n)+F(y,m))/2
 grid=F((mid.numerator*(1<<42))//mid.denominator,1<<42);err=alpha/2
 upper_tail=tail(m-y,m,1-grid)
 lower_tail=tail(x,n,grid)
 if lower_tail>err and upper_tail>err:return 'fail'
 if grid<1 and upper_tail<err and tail(x,n,grid+step)<err:return 'pass'
 lo=cp_lower_exact(x,n,alpha/2);hi=cp_upper_exact(y,m,alpha/2)
 if lo[0]>hi[1]:return 'pass'
 if lo[1]<=hi[0]:return 'fail'
 return 'unresolved'

def holm(tests,alpha=F(1,20)):
 """Threshold-form Holm; unavailable slots remain nonrejectable in family."""
 passed=set()
 while len(passed)<len(tests):
  threshold=alpha/(len(tests)-len(passed))
  new={k for k,fn in tests.items() if k not in passed and fn(threshold)}
  if not new:break
  passed.update(new)
 return passed

def evaluate(data):
 validate(data);rows=data['counts'];paired=data['paired'];n={c:sum(rows[c].values()) for c in CONDITIONS};boundary=[False]
 h1comp={c:(tail(rows[c][TARGETS[c]],n[c],F(1,7)) if n[c] else None) for c in CONDITIONS}
 h1avail=all(h1comp[c] is not None for c in CONDITIONS)
 h3comp={}
 for c in CONDITIONS:
  x=paired[c];tot=sum(x.values());discord=x['target']+x['own']
  h3comp[c]=(max(tail(x['target'],tot,F(1,7)),tail(x['target'],discord,F(1,2))) if tot and discord else None)
 h3avail=all(h3comp[c] is not None for c in CONDITIONS)
 h2avail=all(n[c]>0 for c in CONDITIONS)
 def h2(c,alpha):
  if not h2avail:return False
  states=[cp_comparison(rows[c][TARGETS[c]],n[c],rows[d][TARGETS[c]],n[d],alpha) for d in CONDITIONS if d!=c]
  if 'unresolved' in states:boundary[0]=True
  return all(x=='pass' for x in states)
 tests={'H1':lambda a:h1avail and all(h1comp[c]<a for c in CONDITIONS),
        'H3':lambda a:h3avail and all(h3comp[c]<a for c in CONDITIONS)}
 tests.update({'H2_'+c:(lambda a,c=c:h2(c,a)) for c in CONDITIONS})
 primary=holm(tests);secondary=holm({'H2_'+c:(lambda a,c=c:h2(c,a)) for c in CONDITIONS})
 available={'H1':h1avail,'H3':h3avail,**{'H2_'+c:h2avail for c in CONDITIONS}}
 return {'reject':{k:k in primary for k in CLAIMS},'unavailable':{k:not available[k] for k in CLAIMS},
         'h2_only':{c:'H2_'+c in secondary for c in CONDITIONS},'boundary_unresolved':boundary[0],
         'h1_nominal':{c:(h1comp[c]<F(1,20) if h1comp[c] is not None else None) for c in CONDITIONS}}
