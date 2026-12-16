"""Aggregate predefined synthetic replicate ranges, rejecting gaps and overlaps."""
import argparse
import json
from pathlib import Path
from .synthetic_hypothesis_power import SCENARIOS

def aggregate(records, expected_stop=8000):
    result={}
    for index in range(5):
        parts=sorted((r for r in records if r['scenario_index']==index),key=lambda r:r['start'])
        if not parts: raise ValueError('missing scenario')
        cursor=0; counts={k:0 for k in ('H1','H2','H3')}; unavailable=dict(counts); boundary=0; name=None
        for r in parts:
            if r['start']!=cursor or r['stop_exclusive']<=cursor: raise ValueError('overlap, gap or empty shard')
            if r['seed_formula']!='160042 + 10000000*scenario_index + replicate_index': raise ValueError('seed formula mismatch')
            entries=r['scenarios']
            if len(entries)!=1: raise ValueError('invalid scenario')
            key,entry=next(iter(entries.items()))
            scenario,n,mismatch=SCENARIOS[index]
            if key != f'{scenario}_n{n}_m{mismatch}' or name is not None and key!=name: raise ValueError('changed scenario')
            name=key
            if entry['replications']!=r['stop_exclusive']-r['start']: raise ValueError('replication count mismatch')
            for k in counts:
                if type(entry['global_rejections'][k]) is not int or type(entry['global_unavailable'][k]) is not int or min(entry['global_rejections'][k],entry['global_unavailable'][k])<0 or entry['global_rejections'][k]+entry['global_unavailable'][k]>entry['replications']: raise ValueError('invalid claim counts')
                counts[k]+=entry['global_rejections'][k];unavailable[k]+=entry['global_unavailable'][k]
            if type(entry['h2_boundary_unresolved']) is not int or not 0 <= entry['h2_boundary_unresolved'] <= entry['replications']: raise ValueError('invalid boundary count')
            boundary+=entry['h2_boundary_unresolved'];cursor=r['stop_exclusive']
        if cursor!=expected_stop: raise ValueError('incomplete scenario')
        result[str(index)]={'scenario':name,'rejections':counts,'unavailable':unavailable,'h2_boundary_unresolved':boundary,'replications':cursor}
    if len(records)!=sum(1 for r in records if r['scenario_index'] in range(5)): raise ValueError('unexpected scenario index')
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('inputs',nargs='+',type=Path);parser.add_argument('--expected-stop',type=int,default=8000);args=parser.parse_args()
    records=[json.loads(p.read_text()) for p in args.inputs]
    print(json.dumps(aggregate(records,args.expected_stop),sort_keys=True))

if __name__=='__main__': main()
