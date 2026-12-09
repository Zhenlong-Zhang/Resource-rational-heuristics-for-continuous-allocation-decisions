"""Synthetic interface checks; no historical inputs or sampling."""
import copy
from fractions import Fraction as F
import unittest
from unittest.mock import patch

from src.design_validation.strategy_cards import ask_each_g_reference as reader
from src.design_validation.strategy_cards import q_controller
from src.design_validation.strategy_cards import ask_each_g


def fixture():
    root = {'id': 'synthetic', 'orderedPhysical': ['A', 'B'],
            'task': {'total_millihours': 10000, 'cost_millihours': 1000,
                     'alpha': .5, 'loss_multiplier': 2, 'allocation_denominator': 1000,
                     'report_width': 1., 'gpa_baseline': 3., 'gpa_scale': 1.},
            'logsHex': [[float(0).hex()]*100 for _ in range(2)],
            'display': {'orderEquivalent': True, 'singleReport': [['1.0']*100 for _ in range(2)]}}
    controls = q_controller.controllers(root['orderedPhysical'], 10000, 1000)
    item = {'gpa': ['0', '0'], 'known': ['0', '0'], 'symbols': {},
            'unresolved': ['1/2', '1/2'],
            'unresolvedControllerKnown': ['27/5', '27/5'],
            'unresolvedControllerSymbols': {'random_order_half': ['1/2', '1/2'],
                                            'store': ['1', '1'], 'local_access': ['1', '1']},
            'resolvedCount': 0}
    result = {'schema': 'q-portable-bounded-v1', 'status': 'UNAUTHENTICATED_PARTIAL_CONTRIBUTIONS',
              'byOrder': [copy.deepcopy(item), copy.deepcopy(item)], 'controllers': controls,
              'netValue': None,
              'scope': 'real-exp dyadic160 law; partial certified paths only; no historical parity'}
    return root, result


class ReaderTests(unittest.TestCase):
    def test_independent_dyadic_enclosure(self):
        pair = (F(1, 3), F(1, 3) + F(1, 10**80))
        lo, hi = reader._dyadic(pair)
        self.assertLessEqual(lo, pair[0])
        self.assertGreaterEqual(hi, pair[1])
        self.assertEqual(reader._dyadic((F(1, 3), F(1, 3))), (F(1, 3), F(1, 3)))

    def test_independent_grid_rejects_wrong_choice(self):
        self.assertFalse(reader._unique(('1.0', '1.0'), 8000, F(2), 0))
        self.assertTrue(reader._unique(('1.0', '1.0'), 8000, F(2), 500))

    def test_real_law_against_producer(self):
        root, _ = fixture()
        candidate = ask_each_g.evaluate(root)
        self.assertEqual(reader.verify(root, candidate)['status'], 'PASS_INDEPENDENT_PARTIAL_ARITHMETIC')

    def check(self, root, result):
        law = tuple((F(1, 100), F(1, 100)) for _ in range(100))
        channel = tuple(law for _ in range(100))
        state = {'certificate': {'status': 'UNCERTAIN'}, 'actor': {}, 'ledger': {}}
        with patch.object(reader.external_reference, 'root_law', return_value=law), \
             patch.object(reader.external_reference, 'channel', return_value=channel), \
             patch.object(reader.common_cost_baselines, 'evaluate_g', return_value=state), \
             patch.object(reader.g_actor_reference, 'verify') as replay:
            answer = reader.verify(root, result)
            self.assertEqual(replay.call_count, 1)
            return answer

    def test_unresolved_mass_and_controller(self):
        root, result = fixture()
        self.assertEqual(self.check(root, result)['status'], 'PASS_INDEPENDENT_PARTIAL_ARITHMETIC')

    def test_reject_bad_mass_and_controller(self):
        root, result = fixture()
        result['byOrder'][0]['unresolved'] = ['0', '0']
        with self.assertRaises(ValueError):
            self.check(root, result)
        root, result = fixture()
        result['controllers'][1]['knownSeconds'] = '0'
        with self.assertRaises(ValueError):
            self.check(root, result)

    def test_resolved_conditional_contribution(self):
        root, result = fixture()
        for item in result['byOrder']:
            item.update(gpa=['3', '3'], known=['27/5', '27/5'], unresolved=['0', '0'],
                        unresolvedControllerKnown=['0', '0'], unresolvedControllerSymbols={},
                        symbols={'random_order_half': ['1/2', '1/2'],
                                 'store': ['1', '1'], 'local_access': ['1', '1']},
                        resolvedCount=10000)
        law = tuple((F(1, 100), F(1, 100)) for _ in range(100))
        state = {'certificate': {'status': 'CERTIFIED_UNIQUE', 'chosen': 500},
                 'actor': {'chosen': 500},
                 'ledger': {'pathStatus': 'complete-actor-path', 'knownSeconds': '0',
                            'symbolicUnknownSeconds': {}}}
        with patch.object(reader.external_reference, 'root_law', return_value=law), \
             patch.object(reader.external_reference, 'channel', return_value=tuple(law for _ in range(100))), \
             patch.object(reader.common_cost_baselines, 'evaluate_g', return_value=state), \
             patch.object(reader.g_actor_reference, 'verify'), \
             patch.object(reader, '_utility', return_value=(F(), F())):
            self.assertEqual(reader.verify(root, result)['status'], 'PASS_INDEPENDENT_PARTIAL_ARITHMETIC')
            result['byOrder'][0]['gpa'] = ['4', '4']
            with self.assertRaises(ValueError):
                reader.verify(root, result)

    def test_reject_scope_width_and_display(self):
        root, result = fixture()
        result['byOrder'][0]['unresolved'] = ['0', '1']
        with self.assertRaises(ValueError):
            self.check(root, result)
        root, result = fixture()
        root['display']['singleReport'][0].pop()
        with self.assertRaises(ValueError):
            self.check(root, result)
        root, result = fixture()
        result['scope'] = 'historical parity'
        with self.assertRaises(ValueError):
            self.check(root, result)


if __name__ == '__main__':
    unittest.main()
