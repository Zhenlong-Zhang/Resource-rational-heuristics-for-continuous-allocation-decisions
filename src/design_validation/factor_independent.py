"""Independent assignment census; caller must authenticate scientific inputs."""
from fractions import Fraction
from itertools import permutations
CARDS=('E','G','H','L','Q','F')
CONDITIONS=('C1','C2','C3','C4','C5')

def number(v):
    if isinstance(v,(bool,float)) or not isinstance(v,(str,int)):raise ValueError('numeric representation')
    if isinstance(v,str) and v.lstrip('-').startswith('0x'):return Fraction.from_float(float.fromhex(v))
    return Fraction(v)

def classify(e,domain):
    low,high=[number(v) for v in domain]
    if low<0 or low>high:raise ValueError('domain')
    if e.get('state')=='UNKNOWN':return 'UNKNOWN',None
    if e.get('state')=='EXCLUDED':
        if not low<=number(e['witnessPrice'])<=high or number(e['upper'])>0:raise ValueError('exclusion proof')
        return 'REJECTED',None
    if e.get('state')!='COMPLETE':raise ValueError('edge state')
    v=e['endpoints']
    if not isinstance(v,list) or len(v)!=2 or [number(z['price']) for z in v]!=[low,high]:raise ValueError('endpoints')
    lower=[];upper=[]
    for item in v:
        a,b=item['margin'];a=number(a);b=number(b)
        if a>b:raise ValueError('interval order')
        lower.append(a);upper.append(b)
    if min(lower)>0:return 'CERTIFIED',min(lower)
    if min(upper)<=0:return 'REJECTED',None
    return 'UNKNOWN',None

def condition_status(edges,domain):
    if set(edges)!=set(CARDS):raise ValueError('card roster')
    out={}
    for label in CARDS:
        if set(edges[label])!=set(CARDS)-{label}:raise ValueError('rival roster')
        tests={r:classify(edges[label][r],domain) for r in CARDS if r!=label}
        if all(t[0]=='CERTIFIED' for t in tests.values()):
            m=min(t[1] for t in tests.values());state='CERTIFIED';limits=[r for r in CARDS if r!=label and tests[r][1]==m]
        else:
            m=None;limits=[];state='REJECTED' if any(t[0]=='REJECTED' for t in tests.values()) else 'UNKNOWN'
        out[label]={'state':state,'margin':None if m is None else str(m),'limiting':limits}
    if sum(v['state']=='CERTIFIED' for v in out.values())>1:raise ValueError('incompatible simultaneous strict winners')
    return out

def brute_condition(condition_index,status):
    if condition_index not in range(5) or set(status)!=set(CARDS):raise ValueError('condition')
    cert=[];poss=[]
    for i,assignment in enumerate(permutations(CARDS,5)):
        state=status[assignment[condition_index]]['state']
        if state not in ('CERTIFIED','REJECTED','UNKNOWN'):raise ValueError('status')
        if state=='CERTIFIED':cert.append(i)
        if state!='REJECTED':poss.append(i)
    return set(cert),set(poss)

def brute_pair(statuses):
    if len(statuses)!=5:raise ValueError('conditions')
    cert=[];unknown=[];rejected=[]
    for i,a in enumerate(permutations(CARDS,5)):
        state=[statuses[j][a[j]]['state'] for j in range(5)]
        if 'REJECTED' in state:rejected.append(i)
        elif all(x=='CERTIFIED' for x in state):cert.append(i)
        else:unknown.append(i)
    return {'certified':set(cert),'unknown':set(unknown),'rejected':set(rejected),'possible':set(cert+unknown),'state':'CERTIFIED' if cert else ('REJECTED' if not unknown else 'UNKNOWN')}

def checked_indices(hex_mask):
    if not isinstance(hex_mask,str) or len(hex_mask)!=180 or any(c not in '0123456789abcdef' for c in hex_mask):raise ValueError('mask encoding')
    x=int(hex_mask,16)
    return {i for i in range(720) if x&(1<<i)}
