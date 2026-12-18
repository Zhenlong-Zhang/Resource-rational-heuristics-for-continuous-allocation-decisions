"""Exact mask kernel. Prepared interface only; no source admission or job entry."""
from fractions import Fraction
from itertools import permutations
CARDS=('E','G','H','L','Q','F')
CONDITIONS=('C1','C2','C3','C4','C5')
ASSIGNMENTS=tuple(permutations(CARDS,5))
FULL=(1<<len(ASSIGNMENTS))-1

def rational(value):
    if isinstance(value,(bool,float)) or not isinstance(value,(str,int)):raise ValueError('numeric representation')
    if isinstance(value,str) and value.lstrip('-').startswith('0x'):return Fraction.from_float(float.fromhex(value))
    return Fraction(value)

def interval(value):
    if not isinstance(value,list) or len(value)!=2:raise ValueError('interval')
    lo,hi=map(rational,value)
    if lo>hi:raise ValueError('interval order')
    return lo,hi

def edge_status(edge,domain):
    """Only classify admitted directed edge; external adapter must bind source."""
    left,right=map(rational,domain)
    if left<0 or left>right:raise ValueError('price domain')
    state=edge.get('state')
    if state=='UNKNOWN':return ('UNKNOWN',None)
    if state=='EXCLUDED':
        point=rational(edge['witnessPrice']);upper=rational(edge['upper'])
        if not left<=point<=right or upper>0:raise ValueError('exclusion proof')
        return ('REJECTED',None)
    if state!='COMPLETE':raise ValueError('edge state')
    endpoints=edge['endpoints']
    if not isinstance(endpoints,list) or len(endpoints)!=2:raise ValueError('edge endpoints')
    if tuple(rational(e['price']) for e in endpoints)!=(left,right):raise ValueError('endpoint identity')
    bounds=[interval(e['margin']) for e in endpoints]
    if all(lo>0 for lo,_ in bounds):return ('CERTIFIED',min(lo for lo,_ in bounds))
    if any(hi<=0 for _,hi in bounds):return ('REJECTED',None)
    return ('UNKNOWN',None)

def condition_status(edges,domain):
    if set(edges)!=set(CARDS):raise ValueError('card roster')
    out={}
    for card in CARDS:
        rivals=edges[card]
        if set(rivals)!=set(CARDS)-{card}:raise ValueError('rival roster')
        results={r:edge_status(rivals[r],domain) for r in CARDS if r!=card}
        states=[v[0] for v in results.values()]
        state='CERTIFIED' if all(v=='CERTIFIED' for v in states) else ('REJECTED' if 'REJECTED' in states else 'UNKNOWN')
        margin=min(v[1] for v in results.values()) if state=='CERTIFIED' else None
        limiting=[r for r,v in results.items() if state=='CERTIFIED' and v[1]==margin]
        out[card]={'state':state,'margin':None if margin is None else str(margin),'limiting':limiting}
    if sum(v['state']=='CERTIFIED' for v in out.values())>1:raise ValueError('incompatible simultaneous strict winners')
    return out

def masks(condition_index,status):
    if condition_index not in range(5) or set(status)!=set(CARDS):raise ValueError('condition')
    certified=possible=0
    for i,assignment in enumerate(ASSIGNMENTS):
        state=status[assignment[condition_index]]['state']; bit=1<<i
        if state not in ('CERTIFIED','REJECTED','UNKNOWN'):raise ValueError('label status')
        if state=='CERTIFIED':certified|=bit
        if state!='REJECTED':possible|=bit
    return certified,possible

def pair_intersection(mask_pairs):
    if len(mask_pairs)!=5:raise ValueError('five conditions')
    certified=possible=FULL
    for cert,poss in mask_pairs:
        if not (isinstance(cert,int) and isinstance(poss,int) and 0<=cert<=FULL and 0<=poss<=FULL) or cert&~poss:raise ValueError('mask bounds')
        certified&=cert;possible&=poss
    return {'certified':certified,'possible':possible,'unknown':possible&~certified,'rejected':FULL&~possible,'state':'CERTIFIED' if certified else ('REJECTED' if not possible else 'UNKNOWN')}

def encode_mask(value):
    if not isinstance(value,int) or not 0<=value<=FULL:raise ValueError('mask')
    return format(value,'0180x')

def decode_mask(value):
    if not isinstance(value,str) or len(value)!=180 or any(c not in '0123456789abcdef' for c in value):raise ValueError('mask encoding')
    v=int(value,16)
    if v>FULL:raise ValueError('mask bits')
    return v

def assignment_margin(statuses,assignment):
    """Conservative minimum and all tied conditions, not an upper bound."""
    if len(statuses)!=5 or tuple(assignment) not in ASSIGNMENTS:raise ValueError('assignment')
    values=[]
    for i,c in enumerate(assignment):
        q=statuses[i][c]
        if q['state']!='CERTIFIED' or q['margin'] is None:raise ValueError('uncertified margin')
        values.append(rational(q['margin']))
    v=min(values)
    return {'lower':str(v),'limits':[{'condition':CONDITIONS[i],'card':assignment[i],'rivals':statuses[i][assignment[i]]['limiting']} for i,n in enumerate(values) if n==v]}
