"""Independent exact-grid G certificate software checks."""
import unittest
from src.design_validation.strategy_cards import common_cost_baselines, g_certificate


class GCertificateTest(unittest.TestCase):
    def test_symmetric_unique_center(self):
        actor = common_cost_baselines.decide_g('10.0', '10.0', 1000, 2.0)
        result = g_certificate.certify(['10.0', '10.0'], 1000, 2.0, actor)
        self.assertEqual(result['status'], 'CERTIFIED_UNIQUE')
        self.assertEqual(result['chosen'], 500)

    def test_ambiguous_does_not_certify(self):
        actor = {'actorIdentity': common_cost_baselines.ACTOR_IDENTITY,
                 'actorStatus': 'ambiguous', 'chosen': None}
        self.assertEqual(g_certificate.certify(['10.0', '11.0'], 1000, 2.0, actor)['status'], 'UNRESOLVED')

    def test_root_integration(self):
        root = {'id': ['test', 0, 1], 'display': {'root': ['10.0', '10.0']},
                'task': {'alpha': .5, 'allocation_denominator': 1000, 'gpa_scale': .1,
                         'total_millihours': 1000, 'loss_multiplier': 2.0}}
        out = common_cost_baselines.evaluate_g(root)
        self.assertEqual(out['certificate']['status'], 'CERTIFIED_UNIQUE')
        self.assertEqual(out['ledger']['eventCounts']['common_execution'], 1)
