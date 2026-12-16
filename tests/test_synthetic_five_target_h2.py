"""Synthetic five-H2 unit and generator checks; scheduled execution only."""
import unittest
import json
import tempfile
from pathlib import Path
from copy import deepcopy
from fractions import Fraction as F
from unittest.mock import patch
from tutoring_analysis.synthetic_five_target_h2 import CONDITIONS,CARDS,TARGETS,evaluate,component
from tutoring_analysis.synthetic_five_target_power import generate,simulate
from tutoring_analysis.synthetic_five_target_aggregate import aggregate
from tutoring_analysis.synthetic_five_target_aggregate_reference import receive

def rows():
    result={c:{**{s:0 for s in CARDS},'other_valid':0} for c in CONDITIONS}
    for c in CONDITIONS: result[c][TARGETS[c]]=15
    return result

class Tests(unittest.TestCase):
    def setUp(self):
        # Unit fixtures use an isolated seed, not a replicate from the study.
        seed = patch('tutoring_analysis.synthetic_five_target_power.BASE', 987654321)
        seed.start()
        self.addCleanup(seed.stop)
    def test_independent_fixed_roster_aggregate(self):
        ranges = [(0, 128), (128, 1000)] + [(i, i + 1000) for i in range(1000, 9000, 1000)]
        records = []
        for index, name in enumerate(('global_null', 'moderate', 'strong')):
            for lo, hi in ranges:
                records.append(dict(schema='synthetic-five-target-power-v1', scenario_index=index,
                    scenario=name, start=lo, stop_exclusive=hi, replications=hi-lo,
                    seed_formula='741602001+10000000*scenario_index+replicate_index',
                    assigned_per_condition=100, valid_probability=0.85,
                    each_reject={c: 2 for c in CONDITIONS}, any_reject=3,
                    all_reject=1, unavailable=1, boundary_unresolved=1))
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for i, record in enumerate(records):
                path = Path(directory) / f'{i}.json'
                path.write_text(json.dumps(record))
                paths.append(path)
            self.assertEqual(aggregate(records), receive(paths))
            with self.assertRaises(ValueError):
                receive(paths[:-1] + [paths[0]])
    def test_real_cp_positive(self):
        self.assertTrue(all(evaluate(rows())['decisions'].values()))
    def test_null_equal_counts_no_rejection(self):
        r={c:{**{s:4 for s in CARDS},'other_valid':4} for c in CONDITIONS}
        self.assertFalse(any(evaluate(r)['decisions'].values()))
    def test_empty_group_unavailable(self):
        r=rows();r['C1'][TARGETS['C1']]=0
        self.assertTrue(all(v is None for v in evaluate(r)['decisions'].values()))
    def test_boundary_unresolved(self):
        with patch('tutoring_analysis.synthetic_five_target_h2.component',return_value='unresolved'):
            result=evaluate(rows());self.assertTrue(result['unresolved']);self.assertFalse(any(result['decisions'].values()))
    def test_invalid_counts(self):
        r=rows();r['C1']['E']=-1
        self.assertRaises(ValueError,evaluate,r)
    def test_generator_seed_and_scenario(self):
        self.assertEqual(generate(0,7),generate(0,7));self.assertNotEqual(generate(0,7),generate(1,7))
    def test_range_and_result(self):
        self.assertRaises(ValueError,simulate,0,1,1)
        result=simulate(0,0,2);self.assertEqual(result['replications'],2);self.assertEqual(result['stop_exclusive'],2)
    def test_split_aggregation(self):
        records=[]
        for index in range(3):
            records.extend((simulate(index,0,1),simulate(index,1,2)))
        merged=aggregate(records,2)
        for index,name in enumerate(('global_null','moderate','strong')):
            whole=simulate(index,0,2)
            self.assertEqual(merged[name]['each_reject'],whole['each_reject'])
            for field in ('any_reject','all_reject','unavailable','boundary_unresolved','replications'):
                self.assertEqual(merged[name][field],whole[field])
        self.assertRaises(ValueError,aggregate,records+[records[0]],2)
        self.assertRaises(ValueError,aggregate,records[1:],2)
        broken=[dict(r) for r in records];broken[0]['scenario']='wrong'
        self.assertRaises(ValueError,aggregate,broken,2)
        broken=[dict(r) for r in records];broken[0]['any_reject']=-1
        self.assertRaises(ValueError,aggregate,broken,2)
        for field in ('unavailable','boundary_unresolved'):
            broken=[dict(r) for r in records];broken[0][field]=-1
            self.assertRaises(ValueError,aggregate,broken,2)
        broken=deepcopy(records);broken[0]['each_reject']['C1']=-1
        self.assertRaises(ValueError,aggregate,broken,2)
        broken=[dict(r) for r in records];broken[0]['seed_formula']='wrong'
        self.assertRaises(ValueError,aggregate,broken,2)

if __name__=='__main__':unittest.main()
