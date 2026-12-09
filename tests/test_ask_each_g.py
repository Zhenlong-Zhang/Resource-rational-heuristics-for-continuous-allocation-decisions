"""Synthetic interface and accounting checks; no historical inputs."""
from fractions import Fraction as F
import unittest
from unittest.mock import patch

from src.design_validation.strategy_cards import ask_each_g as q


def root():
    return {'id': ['synthetic', 0, 1], 'orderedPhysical': ['B', 'A'],
            'task': {'total_millihours': 10000, 'cost_millihours': 100,
                     'alpha': .5, 'loss_multiplier': 2, 'allocation_denominator': 1000,
                     'gpa_baseline': 3.5, 'gpa_scale': .03, 'report_width': 1.0},
            'logsHex': [[(0.0).hex()]*100 for _ in range(2)],
            'display': {'orderEquivalent': True, 'root': ['10.0', '20.0'],
                        'singleReport': [['10.0']*100, ['20.0']*100]}}


def sparse_laws(_):
    zero, one = (F(), F()), (F(1), F(1))
    joint = [[[zero for _ in range(100)] for _ in range(100)] for _ in range(2)]
    marginal = [[zero for _ in range(100)] for _ in range(2)]
    for i in range(2):
        joint[i][0][0] = one
        marginal[i][0] = one
    return joint, marginal


def candidate(derived):
    assert derived['display']['root'] == ['10.0', '20.0']
    assert derived['task']['total_millihours'] == 9800
    return {'actor': {'chosen': 500}, 'certificate': {'status': 'CERTIFIED_UNIQUE', 'chosen': 500},
            'ledger': {'pathStatus': 'complete-actor-path', 'knownSeconds': '2',
                       'symbolicUnknownSeconds': {'store': 3}}}


class AskEachGTest(unittest.TestCase):
    def test_real_law_with_real_actor(self):
        value = root()
        value['display']['singleReport'] = [['10.0']*100, ['10.0']*100]
        result = q.evaluate(value)
        for order in result['byOrder']:
            self.assertEqual(order['resolvedCount'], 10000)
            self.assertEqual(order['unresolved'], ['0', '0'])
            self.assertLessEqual(F(order['gpa'][0]), F(order['gpa'][1]))
            self.assertLess(F(order['gpa'][1]) - F(order['gpa'][0]), F(1, 10**10))

    @patch.object(q, '_laws', sparse_laws)
    def test_real_actor_and_certificate_with_synthetic_law(self):
        value = root()
        value['display']['singleReport'] = [['10.0']*100, ['10.0']*100]
        result = q.evaluate(value)
        self.assertEqual([x['physicalQuestionOrder'] for x in result['controllers']],
                         [['B', 'A'], ['A', 'B']])
        for order in result['byOrder']:
            self.assertEqual(order['unresolved'], ['0', '0'])
            self.assertEqual(order['resolvedCount'], 10000)

    def test_joint_is_quantized_before_marginal(self):
        exact = (F(1, 3), F(1, 3))
        lo, hi = q._joint(exact, exact)
        self.assertLessEqual(lo, F(1, 9))
        self.assertGreaterEqual(hi, F(1, 9))
        self.assertEqual((lo*q.SCALE).denominator, 1)
        self.assertEqual((hi*q.SCALE).denominator, 1)

    @patch.object(q, '_laws', sparse_laws)
    @patch.object(q.g_actor_reference, 'verify', return_value={'status': 'fixture'})
    @patch.object(q.common_cost_baselines, 'evaluate_g', side_effect=candidate)
    def test_slots_orders_and_event_cost(self, actor, reader):
        result = q.evaluate(root())
        self.assertEqual(actor.call_count, 1)
        self.assertEqual([x['physicalQuestionOrder'] for x in result['controllers']],
                         [['B', 'A'], ['A', 'B']])
        for order in result['byOrder']:
            self.assertEqual(order['unresolved'], ['0', '0'])
            self.assertEqual(order['known'], ['32/5', '32/5'])
            self.assertEqual(order['symbols']['store'], ['5/2', '5/2'])
            self.assertEqual(order['symbols']['random_order_half'], ['1/2', '1/2'])
        self.assertIsNone(result['netValue'])

    @patch.object(q, '_laws', sparse_laws)
    @patch.object(q.g_actor_reference, 'verify', return_value={'status': 'fixture'})
    @patch.object(q.common_cost_baselines, 'evaluate_g')
    def test_unresolved_never_scored(self, actor, reader):
        actor.return_value = {'certificate': {'status': 'UNRESOLVED'}, 'actor': {}, 'ledger': {}}
        result = q.evaluate(root())
        for order in result['byOrder']:
            self.assertEqual(order['unresolved'], ['1/2', '1/2'])
            self.assertEqual(order['gpa'], ['0', '0'])
            self.assertEqual(order['known'], ['0', '0'])
            self.assertEqual(order['unresolvedControllerKnown'], ['27/5', '27/5'])
            self.assertEqual(order['unresolvedControllerSymbols']['store'], ['1', '1'])
            self.assertEqual(order['resolvedCount'], 0)

    def test_budget_and_display_rejected(self):
        value = root()
        value['task']['total_millihours'] = 200
        with self.assertRaises(ValueError):
            q.evaluate(value)
        value = root()
        value['display']['singleReport'][0].pop()
        with self.assertRaises(ValueError):
            q.evaluate(value)

    @patch.object(q, '_laws', sparse_laws)
    @patch.object(q.g_actor_reference, 'verify', return_value={'status': 'fixture'})
    @patch.object(q.common_cost_baselines, 'evaluate_g', side_effect=candidate)
    def test_mismatched_certificate_is_rejected(self, actor, reader):
        actor.side_effect = None
        actor.return_value = candidate({'display': {'root': ['10.0', '20.0']},
                                        'task': {'total_millihours': 9800}})
        actor.return_value['certificate']['chosen'] = 499
        with self.assertRaises(ValueError):
            q.evaluate(root())
