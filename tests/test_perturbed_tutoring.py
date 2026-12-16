"""Synthetic-only checks for changed-root identity and parameter mapping."""
import copy
import math
import struct
import unittest
from unittest.mock import patch

from src.design_validation import perturbed_tutoring as change
from src.design_validation import perturbed_tutoring_reference as reference


def original(condition='C2'):
    return [{'id': [condition, variant, main], 'orderedPhysical': ['B', 'A'] if main % 2 else ['A', 'B'],
             'orderProof': {'synthetic': True}, 'task': {'scale': 1.0, 'gap_offset': 0,
             'prior_centres': [45, 75], 'prior_spreads': [2, 2], 'max_assessments': 100,
             'report_width': 6, 'total_millihours': 150000, 'cost_millihours': 1200}}
            for variant in range(9) for main in range(1, 11)]


class PerturbationTest(unittest.TestCase):
    def test_mapping_and_preserved_budget(self):
        roots = original()
        spec = {'condition': 'C2', 'centres': [40, 80], 'spreads': [2, 2]}
        transformed = change.tasks(roots, 'C2-gap', spec)
        self.assertEqual(len(transformed), 90)
        self.assertEqual(transformed[0]['task']['prior_centres'], [80, 40])
        self.assertEqual(transformed[1]['task']['prior_centres'], [40, 80])
        self.assertEqual(transformed[0]['task']['max_assessments'], 20)
        self.assertEqual(transformed[0]['task']['total_millihours'], 150000)
        self.assertEqual(roots[0]['task']['max_assessments'], 100)

    def test_missing_roots_and_bad_cost_fail(self):
        spec = {'condition': 'C2', 'centres': [40, 80], 'spreads': [2, 2]}
        with self.assertRaises(ValueError):
            change.tasks(original()[:-1], 'C2-gap', spec)
        bad = copy.deepcopy(original())
        bad[0]['task']['cost_millihours'] = 30000
        with self.assertRaises(ValueError):
            change.tasks(bad, 'C2-gap', spec)

    def test_independent_prior_rejects_consistent_tampering(self):
        baselines = original()
        spec = {'condition': 'C2', 'centres': [40, 80], 'spreads': [2, 2]}
        generated = change.tasks(baselines, 'C2-gap', spec)
        for root in generated:
            logs = []
            for centre, spread in zip(root['task']['prior_centres'], root['task']['prior_spreads']):
                raw = [-0.5 * ((n - centre) / spread) ** 2 for n in range(1, 101)]
                maximum = max(raw)
                normalizer = maximum + math.log(sum(math.exp(v - maximum) for v in raw))
                logs.append([v - normalizer for v in raw])
            root['logsHex'] = [[v.hex() for v in row] for row in logs]
            root['logBits'] = [[struct.pack('>d', v).hex() for v in row] for row in logs]
            root['display'] = {'id': root['id'], 'priorLogBits': copy.deepcopy(root['logBits'])}
        with patch.object(reference.inputs, 'render', side_effect=lambda roots, node: roots):
            self.assertEqual(reference.verify(baselines, generated, 'C2-gap', spec, 'mock')['status'], 'PASS')
            generated[0]['logsHex'][0][0] = (0.0).hex()
            generated[0]['logBits'][0][0] = struct.pack('>d', 0.0).hex()
            generated[0]['display']['priorLogBits'] = copy.deepcopy(generated[0]['logBits'])
            with self.assertRaises(ValueError):
                reference.verify(baselines, generated, 'C2-gap', spec, 'mock')
