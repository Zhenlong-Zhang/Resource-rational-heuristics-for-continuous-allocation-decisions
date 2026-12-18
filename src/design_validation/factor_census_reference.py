"""Independent check of complete factor representation; not source admission."""
from itertools import permutations
from .factor_independent import CARDS,brute_condition,checked_indices
ORDER=('C1','C2','C3','C4','C5')
CODE={'C':'CERTIFIED','R':'REJECTED','U':'UNKNOWN'}

def check_signature(code):
    if not isinstance(code,str) or len(code)!=6 or any(c not in CODE for c in code) or code.count('C')>1:raise ValueError('signature')
    return {card:{'state':CODE[code[i]]} for i,card in enumerate(CARDS)}

def validate(doc,fixed,c2,c3,expected_c2,expected_c3):
    if doc.get('schema')!='factorized-assignment-census-v1' or doc.get('cardOrder')!=list(CARDS) or doc.get('conditionOrder')!=list(ORDER) or doc.get('assignmentCount')!=720 or doc.get('maskBits')!=720 or doc.get('pairs')!=1440*3360 or doc.get('qualification')!='NOT_EVALUATED':raise ValueError('header')
    if len(expected_c2)!=1440 or len(set(expected_c2))!=1440 or len(expected_c3)!=3360 or len(set(expected_c3))!=3360:raise ValueError('expected roster')
    if set(doc['settingToClass'])!={'C2','C3'} or set(doc['settingToClass']['C2'])!=set(expected_c2) or set(doc['settingToClass']['C3'])!=set(expected_c3):raise ValueError('setting roster')
    label_code={'CERTIFIED':'C','REJECTED':'R','UNKNOWN':'U'}
    for condition,records in (('C2',c2),('C3',c3)):
        actual={}
        for item in records:
            key=item['setting_id']; labels=item['labels']
            if key in actual or set(labels)!=set(CARDS):raise ValueError('input setting')
            actual[key]=''.join(label_code[labels[card]['state']] for card in CARDS)
        if actual!=doc['settingToClass'][condition]:raise ValueError('setting labels')
    if set(doc['fixed'])!={'C1','C4','C5'} or set(fixed)!={'C1','C4','C5'}:raise ValueError('fixed roster')
    for condition in ('C1','C4','C5'):
        code=''.join({'CERTIFIED':'C','REJECTED':'R','UNKNOWN':'U'}[fixed[condition][c]['state']] for c in CARDS)
        if doc['fixed'][condition]!=code:raise ValueError('fixed labels')
    if set(doc['classes'])!=set(ORDER):raise ValueError('class roster')
    maps=doc['settingToClass']; expected_codes={'C1':{doc['fixed']['C1']},'C2':set(maps['C2'].values()),'C3':set(maps['C3'].values()),'C4':{doc['fixed']['C4']},'C5':{doc['fixed']['C5']}}
    class_sets={}
    for i,condition in enumerate(ORDER):
        if set(doc['classes'][condition])!=expected_codes[condition]:raise ValueError('class identities')
        class_sets[condition]={}
        for code,value in doc['classes'][condition].items():
            cert,poss=brute_condition(i,check_signature(code))
            if set(value)!={'certified','possible'} or checked_indices(value['certified'])!=cert or checked_indices(value['possible'])!=poss:raise ValueError('class mask')
            class_sets[condition][code]=(cert,poss)
    counts2={};counts3={}
    for code in maps['C2'].values():counts2[code]=counts2.get(code,0)+1
    for code in maps['C3'].values():counts3[code]=counts3.get(code,0)+1
    counts={'CERTIFIED':0,'REJECTED':0,'UNKNOWN':0};full=set(range(len(tuple(permutations(CARDS,5)))))
    for code2,n in counts2.items():
        for code3,m in counts3.items():
            codes=(doc['fixed']['C1'],code2,code3,doc['fixed']['C4'],doc['fixed']['C5']);cert=full.copy();possible=full.copy()
            for c,code in zip(ORDER,codes):
                a,b=class_sets[c][code];cert.intersection_update(a);possible.intersection_update(b)
            state='CERTIFIED' if cert else ('REJECTED' if not possible else 'UNKNOWN');counts[state]+=n*m
    if sum(counts.values())!=1440*3360 or counts!=doc['unrestrictedPairCounts']:raise ValueError('pair census')
    return counts
