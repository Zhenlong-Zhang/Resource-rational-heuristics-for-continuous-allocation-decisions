"""Synthetic-only fixtures; execute on registered Slurm resources."""
import unittest
from copy import deepcopy
from unittest.mock import patch
from fractions import Fraction as F
import random
from tutoring_analysis.synthetic_hypothesis_counts import run, CONDITIONS, CARDS, ref
from tutoring_analysis.synthetic_hypothesis_thresholds import evaluate, holm_decisions
from tutoring_analysis.synthetic_hypothesis_power import generate, SCENARIOS
from tutoring_analysis.synthetic_hypothesis_aggregate import aggregate

def fixture():
    targets=dict(zip(CONDITIONS, ('E','E','E','L','N')))
    counts={c:{**{s:0 for s in CARDS},'other_valid':0} for c in CONDITIONS}
    for c in CONDITIONS:
        counts[c][targets[c]]=2
        counts[c][next(s for s in CARDS if s != targets[c])]=1
    paired={c:{'target':2,'own':1,'other':0} for c in CONDITIONS}
    flow={c:{'wisdom_skip':0,'wisdom_missing':0,'self_other':0,'self_blank_other':0,'self_skip':0,'self_missing':0} for c in CONDITIONS}
    return {'schema':'synthetic-hypothesis-counts-v1','origin':'synthetic_hand','targets':targets,'counts':counts,'paired':paired,'flow':flow}

class SyntheticHypothesisTest(unittest.TestCase):
    def test_duplicate_target_conflict(self):
        result=run(fixture()); self.assertFalse(result['all_five_strict_h2_possible']); self.assertEqual(result['duplicate_targets'],['E'])
    def test_distinct_targets(self):
        f=fixture(); f['targets']=dict(zip(CONDITIONS, CARDS[:5])); f['paired']={c:{'target':0,'own':0,'other':0} for c in CONDITIONS}; self.assertTrue(run(f)['all_five_strict_h2_possible'])
    def test_empty_condition(self):
        f=fixture(); f['counts']['C1']={**{s:0 for s in CARDS},'other_valid':0}; f['paired']['C1']={'target':0,'own':0,'other':0}; r=run(f); self.assertIsNone(r['H1']['C1']); self.assertIsNone(r['H2']['C2']); self.assertIsNone(r['H3']['C1'])
    def test_valid_other_and_paired_zero_discordance(self):
        f=fixture(); f['counts']['C1']['other_valid']=2; f['paired']['C1']={'target':0,'own':0,'other':3}; r=run(f); self.assertIsNone(r['H3']['C1']); self.assertIsNotNone(r['H1']['C1'])
    def test_reject_nonsynthetic_and_bad_subgroup(self):
        f=fixture(); f['origin']='participant'; self.assertRaises(Exception,run,f)
        f=fixture(); f['paired']['C1']['target']=9; self.assertRaises(Exception,run,f)
    def test_paired_exact_values(self):
        r=run(fixture()); expected=max(ref.binomial_tail(2,3,F(1,7)),ref.binomial_tail(2,3,F(1,2)))
        self.assertEqual(ref.decoded(r['H3']['C1']),expected)
    def test_invalid_joint_and_flow(self):
        f=fixture(); f['paired']['C1']={'target':1,'own':2,'other':0}; self.assertRaises(Exception,run,f)
        f=fixture(); f['flow']['C1']['self_other']=1; self.assertRaises(Exception,run,f)
    def test_technical_failure_propagation(self):
        with patch.object(ref,'h2_pair',return_value=ref.unavailable('numerical',technical=True)):
            r=run(fixture()); self.assertEqual(r['status'],'technical_unresolved'); self.assertIsNone(r['H2_five_holm']); self.assertIsNone(r['three_global_holm'])
    def test_global_duplicate_unavailable(self):
        r=run(fixture()); self.assertEqual(r['H2_global']['reason'],'contradictory_strict_duplicate_targets'); self.assertIsNone(r['three_global_holm']['H2'])
    def test_holm_reference(self):
        self.assertEqual(ref.holm_exact([F(1,100),F(2,100),F(3,100),F(4,100),F(5,100)]),[F(5,100),F(8,100),F(9,100),F(9,100),F(9,100)])
    def test_holm_simultaneous_first_pass(self):
        p={'a':F(1,100),'b':F(1,100),'c':F(4,100)}
        self.assertEqual(holm_decisions({k:(lambda alpha,v=v:v<alpha) for k,v in p.items()}),set(p))
    def test_holm_strict_boundary(self):
        p={'a':F(1,60),'b':F(1,2),'c':F(1,2)}
        self.assertEqual(holm_decisions({k:(lambda alpha,v=v:v<alpha) for k,v in p.items()}),set())
    def test_seeded_replicate_is_split_invariant(self):
        seed=998867  # Isolated fixture seed, not a registered simulation replicate.
        self.assertEqual(generate(random.Random(seed),'alternative',6,0.4),generate(random.Random(seed),'alternative',6,0.4))
    def test_aggregate_rejects_gap_and_overlap(self):
        def record(i,a,b):
            scenario,n,mismatch=SCENARIOS[i];key=f'{scenario}_n{n}_m{mismatch}'
            return {'scenario_index':i,'start':a,'stop_exclusive':b,'seed_formula':'160042 + 10000000*scenario_index + replicate_index','scenarios':{key:{'global_rejections':{'H1':0,'H2':0,'H3':0},'global_unavailable':{'H1':0,'H2':0,'H3':0},'h2_boundary_unresolved':0,'replications':b-a}}}
        records=[record(i,a,b) for i in range(5) for a,b in ((0,2),(2,4))]
        self.assertEqual(aggregate(records,4)['0']['replications'],4)
        self.assertRaises(ValueError,aggregate,records+[record(0,1,2)],4)
        self.assertRaises(ValueError,aggregate,[r for r in records if not (r['scenario_index']==0 and r['start']==2)],4)
    def test_overlapping_cp_bounds_are_flagged(self):
        f=fixture(); f['targets']=dict(zip(CONDITIONS,CARDS[:5]))
        for c in CONDITIONS:
            f['counts'][c]={**{s:0 for s in CARDS},'other_valid':0}; f['counts'][c][f['targets'][c]]=15
            f['paired'][c]={'target':15,'own':0,'other':0}
        with patch.object(ref,'cp_lower',return_value=(F(1,3),F(2,3))),patch.object(ref,'cp_upper',return_value=(F(1,2),F(3,4))):
            result=evaluate(f); self.assertTrue(result['boundary_unresolved']); self.assertFalse(result['H2'])
    def test_h2_shared_group_four_pairs(self):
        r=run(fixture()); self.assertEqual(r['H2']['C5']['status'],'available')
    def test_threshold_matches_exact_when_decisive(self):
        f=fixture(); f['targets']=dict(zip(CONDITIONS,CARDS[:5])); f['paired']={c:{'target':0,'own':0,'other':0} for c in CONDITIONS}
        r=run(f); decisions=evaluate(f)
        for name,b in r['three_global_holm'].items():
            if b is not None and ref.decoded(b['lower'])>=F(1,20): self.assertFalse(decisions[name])
            if b is not None and ref.decoded(b['upper'])<F(1,20): self.assertTrue(decisions[name])
    def test_generated_joint_counts_and_threshold_agreement(self):
        for scenario in ('global_null','partial_null','alternative','duplicate_targets'):
            f=generate(random.Random(998866),scenario,6,0.4)
            exact=run(f); threshold=evaluate(f)
            for name,b in exact['three_global_holm'].items():
                if b is None: self.assertIsNone(threshold[name])
                elif ref.decoded(b['lower'])>=F(1,20): self.assertFalse(threshold[name])
                elif ref.decoded(b['upper'])<F(1,20): self.assertTrue(threshold[name])
    def test_threshold_h2_success_with_certified_fixture(self):
        f=fixture(); f['targets']=dict(zip(CONDITIONS,CARDS[:5]))
        for c in CONDITIONS:
            f['counts'][c]={**{s:0 for s in CARDS},'other_valid':0}
            f['counts'][c][f['targets'][c]]=10
            f['paired'][c]={'target':10,'own':0,'other':0}
        def lower(x,n,a): return (F(3,4),F(3,4)) if x else (F(0),F(0))
        def upper(x,n,a): return (F(1,4),F(1,4)) if not x else (F(1),F(1))
        with patch.object(ref,'cp_lower',side_effect=lower),patch.object(ref,'cp_upper',side_effect=upper):
            self.assertTrue(evaluate(f)['H2'])
    def test_real_cp_h2_positive_exact_and_threshold(self):
        f=fixture(); f['targets']=dict(zip(CONDITIONS,CARDS[:5]))
        for c in CONDITIONS:
            f['counts'][c]={**{s:0 for s in CARDS},'other_valid':0}
            f['counts'][c][f['targets'][c]]=15
            f['paired'][c]={'target':15,'own':0,'other':0}
        exact=run(f); fast=evaluate(f)
        self.assertLess(ref.decoded(exact['three_global_holm']['H2']['upper']),F(1,20))
        self.assertTrue(fast['H2'])
    def test_holm_second_and_third_thresholds(self):
        for vals,expected in [((F(1,1000),F(1,40),F(1,2)),{'a'}),((F(1,1000),F(1,100),F(1,20)),{'a','b'})]:
            tests={k:(lambda alpha,v=v:v<alpha) for k,v in zip(('a','b','c'),vals)}
            self.assertEqual(holm_decisions(tests),expected)

if __name__ == '__main__': unittest.main()
