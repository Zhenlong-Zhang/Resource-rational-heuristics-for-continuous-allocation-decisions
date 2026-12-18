"""Lossless assignment-class factorization; requires separately admitted inputs."""
from .factor_core import CARDS,FULL,masks,pair_intersection,encode_mask
LABEL_CODE={'CERTIFIED':'C','REJECTED':'R','UNKNOWN':'U'}
CODE_LABEL={v:k for k,v in LABEL_CODE.items()}

def signature(status):
    if set(status)!=set(CARDS):raise ValueError('card roster')
    try:code=''.join(LABEL_CODE[status[c]['state']] for c in CARDS)
    except (KeyError,TypeError):raise ValueError('status') from None
    if code.count('C')>1:raise ValueError('incompatible simultaneous strict winners')
    return code

def status_for_signature(code):
    if not isinstance(code,str) or len(code)!=6 or any(v not in CODE_LABEL for v in code) or code.count('C')>1:raise ValueError('signature')
    return {c:{'state':CODE_LABEL[code[i]]} for i,c in enumerate(CARDS)}

def class_masks(condition_index,code):
    cert,poss=masks(condition_index,status_for_signature(code))
    return {'certified':encode_mask(cert),'possible':encode_mask(poss)}

def group(rows,expected):
    """Every input setting id must exactly match a separately authenticated roster."""
    if len(expected)!=len(set(expected)):raise ValueError('expected duplicate')
    seen={};groups={}
    for row in rows:
        key=row['setting_id']
        if key in seen:raise ValueError('setting duplicate')
        code=signature(row['labels']);seen[key]=code;groups[code]=groups.get(code,0)+1
    if set(seen)!=set(expected):raise ValueError('setting roster')
    return seen,groups

def census(fixed,c2,c3,expected_c2,expected_c3):
    """Compressed all-pair census; no scientific claim unless inputs are admitted."""
    if set(fixed)!={'C1','C4','C5'}:raise ValueError('fixed roster')
    if len(expected_c2)!=1440 or len(expected_c3)!=3360:raise ValueError('grid size')
    fixed_codes={c:signature(fixed[c]) for c in ('C1','C4','C5')}
    map2,counts2=group(c2,expected_c2);map3,counts3=group(c3,expected_c3)
    classes={}
    for c,index,codes in (('C1',0,{fixed_codes['C1']}),('C2',1,set(counts2)),('C3',2,set(counts3)),('C4',3,{fixed_codes['C4']}),('C5',4,{fixed_codes['C5']})):
        classes[c]={code:class_masks(index,code) for code in sorted(codes)}
    summary={'CERTIFIED':0,'REJECTED':0,'UNKNOWN':0}
    for a,n in counts2.items():
        for b,m in counts3.items():
            signatures=(fixed_codes['C1'],a,b,fixed_codes['C4'],fixed_codes['C5']);pairs=[]
            for c,code in zip(('C1','C2','C3','C4','C5'),signatures):
                v=classes[c][code];pairs.append((int(v['certified'],16),int(v['possible'],16)))
            summary[pair_intersection(pairs)['state']]+=n*m
    if sum(summary.values())!=1440*3360:raise ValueError('pair census')
    return {'schema':'factorized-assignment-census-v1','cardOrder':list(CARDS),'conditionOrder':['C1','C2','C3','C4','C5'],'assignmentCount':720,'maskBits':720,'fixed':fixed_codes,'settingToClass':{'C2':map2,'C3':map3},'classes':classes,'unrestrictedPairCounts':summary,'pairs':1440*3360,'qualification':'NOT_EVALUATED','scope':'PREPARED_FACTOR_MATH_ONLY_REQUIRES_ACCEPTED_EDGE_ADAPTER'}
