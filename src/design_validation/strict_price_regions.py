"""Exact intersection of already-authorized strict lower halfspaces."""
from fractions import Fraction

def number(x):
    if isinstance(x,(float,bool)) or not isinstance(x,(int,str)):raise ValueError('number')
    if isinstance(x,str) and x.lstrip('-').startswith('0x'):return Fraction.from_float(float.fromhex(x))
    return Fraction(x)

def strict_region(constraints,domain):
    """a-b*rho>0; an empty result is not a proof of true inferiority."""
    if not isinstance(constraints,list) or not constraints:raise ValueError('constraints')
    left,right=map(number,domain)
    if left<0 or left>right:raise ValueError('domain')
    if any(edge.get('state')!='COMPLETE' for edge in constraints):return {'state':'UNKNOWN_INPUT'}
    lclosed=rclosed=True
    for edge in constraints:
        a,b=number(edge['gpaLower']),number(edge['timeUpper'])
        if b==0:
            if a<=0:return {'state':'NO_CERTIFICATE'}
            continue
        cut=a/b
        if b>0:
            if cut<right:right=cut;rclosed=False
            elif cut==right:rclosed=False
        else:
            if cut>left:left=cut;lclosed=False
            elif cut==left:lclosed=False
        if left>right or (left==right and not(lclosed and rclosed)):return {'state':'NO_CERTIFICATE'}
    return {'state':'CERTIFIED_REGION','left':str(left),'leftClosed':lclosed,'right':str(right),'rightClosed':rclosed}

def intersect(regions):
    if not regions:raise ValueError('regions')
    if any(r.get('state')=='UNKNOWN_INPUT' for r in regions):return {'state':'UNKNOWN_INPUT'}
    if any(r.get('state')=='NO_CERTIFICATE' for r in regions):return {'state':'NO_CERTIFICATE'}
    if any(r.get('state')!='CERTIFIED_REGION' for r in regions):raise ValueError('region state')
    left=max(number(r['left']) for r in regions);right=min(number(r['right']) for r in regions)
    lc=all(r['leftClosed'] for r in regions if number(r['left'])==left)
    rc=all(r['rightClosed'] for r in regions if number(r['right'])==right)
    if left>right or (left==right and not(lc and rc)):return {'state':'NO_CERTIFICATE'}
    return {'state':'CERTIFIED_REGION','left':str(left),'leftClosed':lc,'right':str(right),'rightClosed':rc}
