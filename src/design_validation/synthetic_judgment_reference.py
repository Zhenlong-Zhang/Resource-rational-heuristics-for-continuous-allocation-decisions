"""Independent synthetic RNG replay, paired inference and source-only receiving."""
import gzip,hashlib,json,os,random,sys
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from .synthetic_binomial_reference import upper_tail,lower_bracket,upper_bracket
CONDS=('C1','C2','C3','C4','C5');CARDS=('E','G','H','L','Q','F');MENU=CARDS+('Other',)
TARGET=dict(zip(CONDS,('E','G','Q','L','F')));CLAIMS=('H1','H2_C1','H2_C2','H2_C3','H2_C4','H2_C5','H3')
FLOW=('assigned','wisdom_skip','self_missing','self_other','self_blank_other','self_skip','withdrawn','self_target','mismatch')
SIZES=(100,193,300);REPS=13000;SEED=2026121701
SCENARIOS=(('global_null',('1/7',)*5,(85,)*5,'independent',CLAIMS),('partial_null',('1/8','1/4','1/4','1/4','1/4'),(85,)*5,'independent',('H1','H2_C1','H3')),('moderate',('1/4',)*5,(85,)*5,'independent',()),('strong',('1/2',)*5,(85,)*5,'independent',()),('unequal_missing',('1/4',)*5,(70,80,85,90,95),'independent',()),('postchoice_selection',('1/7',)*5,(85,)*5,'postchoice',('H1','H2_C1','H2_C2','H2_C3','H2_C4','H2_C5')))

def replay(index,n_index,replicate):
 name,probs,valid,mode,_=SCENARIOS[index];rng=random.Random(SEED+10000000*index+100000*n_index+replicate);n=SIZES[n_index];tables=[];skips=[]
 for j,c in enumerate(CONDS):
  t=MENU.index(TARGET[c]);others=[k for k in range(7) if k!=t];named=[k for k in range(6) if k!=t];prob=F(probs[j]);table=[[0 for _ in range(11)] for _ in range(7)];skipped=0
  for _ in range(n):
   if rng.randrange(100)>=valid[j]:skipped+=1;continue
   w=t if rng.randrange(prob.denominator)<prob.numerator else others[rng.randrange(len(others))]
   category=rng.randrange(10)
   if category==0:s=9
   elif category==1:s=6
   else:
    pr=F(1,6) if mode=='independent' else F(1,10) if w==t else F(7,10)
    s=t if rng.randrange(pr.denominator)<pr.numerator else named[rng.randrange(len(named))]
   table[w][s]+=1
  tables.append(table);skips.append(skipped)
 return tables,skips

def extract(n,tables,skips):
 if len(set(TARGET.values()))!=len(CONDS):raise ValueError('duplicate target outside fixed synthetic roster')
 if type(n)!=int or n not in SIZES or len(tables)!=5 or len(skips)!=5:raise ValueError('table roster')
 result={}
 for j,c in enumerate(CONDS):
  t=tables[j];sk=skips[j];target=MENU.index(TARGET[c])
  if len(t)!=7 or any(len(row)!=11 or any(type(v)!=int or v<0 for v in row) for row in t) or type(sk)!=int or sk<0:raise ValueError('table shape')
  row={name:sum(t[i]) for i,name in enumerate(MENU)}
  if sum(t[i][10] for i in range(7))!=0:raise ValueError('withdrawn observations must not enter wisdom denominator')
  paired={'target':sum(t[target][s] for s in range(6) if s!=target),'own':sum(t[s][s] for s in range(6) if s!=target),'other':sum(t[w][s] for w in range(7) for s in range(6) if s!=target and w!=target and w!=s)}
  flow={'assigned':n,'wisdom_skip':sk,'self_missing':sum(t[w][9] for w in range(7)),'self_other':sum(t[w][6] for w in range(7)),'self_blank_other':sum(t[w][7] for w in range(7)),'self_skip':sum(t[w][8] for w in range(7)),'withdrawn':sum(t[w][10] for w in range(7)),'self_target':sum(t[w][target] for w in range(7)),'mismatch':sum(paired.values())}
  if n!=sum(row.values())+sk or sum(row.values())!=sum(flow[k] for k in ('self_missing','self_other','self_blank_other','self_skip','withdrawn','self_target','mismatch')):raise ValueError('flow partition')
  result[c]={'counts':row,'paired':paired,'flow':flow}
 return result

@lru_cache(maxsize=4096,typed=True)
def cp_state(x,n,y,m,alpha):
 # Independent grid certificate: the exact CDF is the complement of the
 # upper tail; strict inequalities imply the original 42-bit bracket order.
 # Equality and ambiguous ordering keep the unchanged reference inversion.
 if any(type(v) is not int for v in (x,n,y,m)) or n<=0 or m<=0 or not 0<=x<=n or not 0<=y<=m or not 0<alpha<1:raise ValueError('CP comparison domain')
 if x==0 or y==m:return 'fail'
 steps=1<<42; midpoint=(F(x,n)+F(y,m))/2
 grid=F((midpoint.numerator*steps)//midpoint.denominator,steps); error=alpha/2
 cdf=1-upper_tail(y+1,m,grid)
 if upper_tail(x,n,grid)>error and cdf>error:return 'fail'
 if grid<1 and cdf<error and upper_tail(x,n,grid+F(1,steps))<error:return 'pass'
 lower=lower_bracket(x,n,alpha/2);upper=upper_bracket(y,m,alpha/2)
 if lower[0]>upper[1]:return 'pass'
 if lower[1]<=upper[0]:return 'fail'
 return 'unresolved'

def evaluate(d):
 ns={c:sum(d[c]['counts'].values()) for c in CONDS};boundary=[False]
 h1={c:(upper_tail(d[c]['counts'][TARGET[c]],ns[c],F(1,7)) if ns[c] else None) for c in CONDS};h3={}
 for c in CONDS:
  sub=d[c]['paired'];total=sum(sub.values());discord=sub['target']+sub['own']
  h3[c]=max(upper_tail(sub['target'],total,F(1,7)),upper_tail(sub['target'],discord,F(1,2))) if total and discord else None
 av1=all(h1[c] is not None for c in CONDS);av2=all(ns[c]>0 for c in CONDS);av3=all(h3[c] is not None for c in CONDS)
 def pass_h2(c,alpha):
  if not av2:return False
  states=[cp_state(d[c]['counts'][TARGET[c]],ns[c],d[z]['counts'][TARGET[c]],ns[z],alpha) for z in CONDS if z!=c]
  if 'unresolved' in states:boundary[0]=True
  return all(s=='pass' for s in states)
 def closure(family):
  passed=set()
  while len(passed)<len(family):
   threshold=F(1,20)/(len(family)-len(passed));new=[]
   for claim in family:
    if claim in passed:continue
    if claim=='H1':ok=av1 and all(h1[c]<threshold for c in CONDS)
    elif claim=='H3':ok=av3 and all(h3[c]<threshold for c in CONDS)
    else:ok=pass_h2(claim[3:],threshold)
    if ok:new.append(claim)
   if not new:break
   passed.update(new)
  return passed
 primary=closure(('H1','H3')+tuple('H2_'+c for c in CONDS));secondary=closure(tuple('H2_'+c for c in CONDS))
 available={'H1':av1,'H3':av3,**{'H2_'+c:av2 for c in CONDS}}
 return {'reject':{k:k in primary for k in CLAIMS},'unavailable':{k:not available[k] for k in CLAIMS},'h2_only':{c:'H2_'+c in secondary for c in CONDS},'boundary_unresolved':boundary[0],'h1_nominal':{c:(h1[c]<F(1,20) if h1[c] is not None else None) for c in CONDS}}
