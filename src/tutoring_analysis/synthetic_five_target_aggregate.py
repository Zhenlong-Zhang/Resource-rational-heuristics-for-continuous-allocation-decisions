"""Accept only complete nonoverlapping prespecified synthetic shard ranges."""
import argparse
import json
from pathlib import Path
from .synthetic_five_target_power import SCENARIOS
from .synthetic_five_target_h2 import CONDITIONS

def aggregate(records,stop=9000):
    if any(r['scenario_index'] not in range(3) for r in records): raise ValueError('unknown scenario')
    out={}
    for i,(name,_,_) in enumerate(SCENARIOS):
        parts=sorted((r for r in records if r['scenario_index']==i),key=lambda r:r['start'])
        cursor=0; each={c:0 for c in CONDITIONS};totals={k:0 for k in ('any_reject','all_reject','unavailable','boundary_unresolved')}
        for r in parts:
            if r['schema']!='synthetic-five-target-power-v1' or r['scenario']!=name or r['start']!=cursor or r['stop_exclusive']<=cursor: raise ValueError('scenario/range mismatch')
            if r['seed_formula']!='741602001+10000000*scenario_index+replicate_index' or r['assigned_per_condition']!=100 or r['valid_probability']!=0.85: raise ValueError('design mismatch')
            n=r['stop_exclusive']-cursor
            if r['replications']!=n or set(r['each_reject'])!=set(CONDITIONS): raise ValueError('roster mismatch')
            vals=list(r['each_reject'].values())+[r[k] for k in totals]
            if any(type(x) is not int or x<0 or x>n for x in vals): raise ValueError('bad count')
            if any(not r['all_reject']<=v<=r['any_reject'] for v in r['each_reject'].values()) or r['any_reject']+r['unavailable']>n: raise ValueError('inconsistent counts')
            for c in CONDITIONS:each[c]+=r['each_reject'][c]
            for k in totals:totals[k]+=r[k]
            cursor=r['stop_exclusive']
        if cursor!=stop:raise ValueError('missing or incomplete scenario')
        out[name]={'replications':cursor,'each_reject':each,**totals}
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--expected-stop',type=int,default=9000);a=p.parse_args()
    print(json.dumps(aggregate([json.loads(x.read_text()) for x in a.inputs],a.expected_stop),sort_keys=True))
