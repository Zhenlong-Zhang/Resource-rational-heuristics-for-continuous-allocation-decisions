"""Prespecified five-IUT simulation; scenario targets are hypothetical."""
import argparse
import json
import random
from .synthetic_five_target_h2 import CONDITIONS, CARDS, TARGETS, evaluate

SCENARIOS=(('global_null',1,7),('moderate',1,4),('strong',1,2))
BASE=741602001

def generate(index,replicate):
    rng=random.Random(BASE+index*10000000+replicate)
    name,num,den=SCENARIOS[index]
    rows={}
    for c in CONDITIONS:
        row={**{s:0 for s in CARDS},'other_valid':0}
        choices=list(CARDS)+['other_valid']
        weights=[(den-num) for _ in choices]
        weights[choices.index(TARGETS[c])]=6*num
        for _ in range(100):
            if rng.randrange(100)>=85: continue
            row[rng.choices(choices,weights=weights,k=1)[0]]+=1
        rows[c]=row
    return rows

def simulate(index,start,stop):
    if index not in range(3) or not 0<=start<stop<=9000: raise ValueError('invalid range')
    each={c:0 for c in CONDITIONS}; any_reject=all_reject=unavailable=uncertain=0
    for i in range(start,stop):
        result=evaluate(generate(index,i));d=result['decisions'];uncertain+=int(result['unresolved'])
        if any(v is None for v in d.values()): unavailable+=1;continue
        for c in CONDITIONS: each[c]+=int(d[c])
        any_reject+=int(any(d.values()));all_reject+=int(all(d.values()))
    return {'schema':'synthetic-five-target-power-v1','scenario_index':index,'scenario':SCENARIOS[index][0],
            'start':start,'stop_exclusive':stop,'seed_formula':'741602001+10000000*scenario_index+replicate_index',
            'assigned_per_condition':100,'valid_probability':0.85,'replications':stop-start,
            'each_reject':each,'any_reject':any_reject,'all_reject':all_reject,'unavailable':unavailable,'boundary_unresolved':uncertain}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scenario-index',type=int,required=True);p.add_argument('--start',type=int,required=True);p.add_argument('--stop',type=int,required=True);a=p.parse_args()
    print(json.dumps(simulate(a.scenario_index,a.start,a.stop),sort_keys=True))
