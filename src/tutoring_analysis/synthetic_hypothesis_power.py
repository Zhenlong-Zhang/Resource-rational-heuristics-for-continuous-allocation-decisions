"""Fixed, illustrative synthetic scenarios, never participant data."""
import json
import random
import argparse
from fractions import Fraction as F
from .synthetic_hypothesis_counts import run, CONDITIONS, CARDS, ref
from .synthetic_hypothesis_thresholds import evaluate

SCENARIOS = (('global_null',20,0.4), ('partial_null',20,0.4), ('alternative',20,0.4), ('alternative',50,0.7), ('duplicate_targets',20,0.4))
REPS = 128
SEED = 160042

def generate(rng, scenario, n, mismatch):
    target_map = dict(zip(CONDITIONS, ('E','G','Q','L','N') if scenario != 'duplicate_targets' else ('E','E','E','L','N')))
    counts = {}; paired = {}; flow = {}
    for c in CONDITIONS:
        target = target_map[c]
        weights = [1]*7
        if scenario == 'alternative' or scenario == 'partial_null' and c == 'C5':
            weights = [1]*7; weights[CARDS.index(target)] = 6
        row={**{s:0 for s in CARDS},'other_valid':0}; sub={'target':0,'own':0,'other':0}
        f={'wisdom_skip':0,'wisdom_missing':0,'self_other':0,'self_blank_other':0,'self_skip':0,'self_missing':0}
        for _ in range(n):
            if rng.random()<0.15:
                f['wisdom_skip']+=1; continue
            chosen=rng.choices(list(CARDS)+['other_valid'],weights=weights,k=1)[0];row[chosen]+=1
            x=rng.random()
            if x<0.15: f['self_missing']+=1
            elif x<0.25: f['self_other']+=1
            elif x<0.25+mismatch:
                own=rng.choice([s for s in CARDS if s != target])
                if chosen==target: sub['target']+=1
                elif chosen==own: sub['own']+=1
                else: sub['other']+=1
        counts[c]=row;paired[c]=sub;flow[c]=f
    return {'schema':'synthetic-hypothesis-counts-v1','origin':'synthetic_hand','targets':target_map,'counts':counts,'paired':paired,'flow':flow}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--scenario-index',type=int,choices=range(len(SCENARIOS)),required=True)
    parser.add_argument('--start',type=int,default=0);parser.add_argument('--stop',type=int,default=REPS)
    args=parser.parse_args(); index=args.scenario_index;out={}
    if not 0 <= args.start < args.stop <= 10000000: parser.error('invalid nonoverlapping replicate range')
    for scenario,n,mismatch in (SCENARIOS[index],):
        rejected={k:0 for k in ('H1','H2','H3')}; unavailable={k:0 for k in rejected}; unresolved=0
        for replicate in range(args.start,args.stop):
            rng=random.Random(SEED+index*10000000+replicate)
            result=evaluate(generate(rng,scenario,n,mismatch))
            unresolved+=int(result.get('boundary_unresolved',False))
            for claim in rejected:
                decision=result[claim]
                if decision is None: unavailable[claim]+=1
                elif decision: rejected[claim]+=1
        out[f'{scenario}_n{n}_m{mismatch}']={'global_rejections':rejected,'global_unavailable':unavailable,'h2_boundary_unresolved':unresolved,'replications':args.stop-args.start}
    print(json.dumps({'seed_formula':'160042 + 10000000*scenario_index + replicate_index','scenario_index':index,'start':args.start,'stop_exclusive':args.stop,'scenarios':out,'precision':'requires aggregation of the declared fixed complete replicate range','interpretation':'under global_null named self-report is independent and uniform among non-target named cards, so target and own wisdom rates both equal 1/7 in the mismatch subgroup; illustrative Monte Carlo only'},sort_keys=True))

if __name__=='__main__': main()
