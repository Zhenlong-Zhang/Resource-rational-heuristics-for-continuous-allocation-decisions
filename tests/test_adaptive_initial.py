"""Synthetic initial decisions, without latent or report generation."""
import unittest
from unittest.mock import patch
from fractions import Fraction
from src.design_validation.strategy_cards import adaptive_initial, adaptive_initial_reference


def root(condition='C1'):
    return {'id': [condition, 0, 1], 'task': {'total_millihours': 1000}}


class InitialTest(unittest.TestCase):
    def test_real_c4_lower_alias_without_draws(self):
        value = {'id': ['C4', 0, 1], 'orderedPhysical': ['A', 'B'],
                 'logsHex': [[float(0 if i == centre else -1000).hex() for i in range(100)]
                             for centre in (9, 89)],
                 'display': {'root': ['10.0', '90.0']},
                 'task': {'condition_id': 'C4', 'template_id': 'synthetic', 'scale': 1.,
                          'gap_offset': 0., 'prior_centres': [10., 90.], 'prior_spreads': [1., 1.],
                          'report_width': 1000., 'total_millihours': 10000, 'cost_millihours': 100,
                          'repeat_count_per_30': 1, 'allocation_denominator': 1000, 'max_assessments': 20,
                          'alpha': .5, 'loss_multiplier': 2., 'gpa_baseline': 3.5, 'gpa_scale': .03}}
        result = adaptive_initial.evaluate(value)
        self.assertEqual(result['status'], 'CANDIDATE_NO_QUESTION_ALIAS')
        self.assertEqual(result['alias'], 'L')
        self.assertEqual(adaptive_initial_reference.verify(value, result)['status'], 'PASS_INDEPENDENT_CURRENT_ROOT_ALIAS')

    def test_real_synthetic_root_without_draws(self):
        value = {'id': ['C1', 0, 1], 'orderedPhysical': ['A', 'B'],
                 'logsHex': [[float(0 if i == 9 else -1000).hex() for i in range(100)] for _ in range(2)],
                 'display': {'root': ['10.0', '10.0']},
                 'task': {'condition_id': 'C1', 'template_id': 'synthetic', 'scale': 1.,
                          'gap_offset': 0., 'prior_centres': [10., 10.], 'prior_spreads': [1., 1.],
                          'report_width': 1000., 'total_millihours': 100000, 'cost_millihours': 100,
                          'repeat_count_per_30': 1, 'allocation_denominator': 1000, 'max_assessments': 20,
                          'alpha': .5, 'loss_multiplier': 2., 'gpa_baseline': 3.5, 'gpa_scale': .03}}
        result = adaptive_initial.evaluate(value)
        check = adaptive_initial_reference.verify(value, result)
        self.assertEqual(result['status'], 'CANDIDATE_NO_QUESTION_ALIAS')
        self.assertEqual(check['status'], 'PASS_INDEPENDENT_CURRENT_ROOT_ALIAS')
        self.assertNotIn('latent', result)
        bad = dict(result, gpa=['-1000', '-999'])
        with self.assertRaises(ValueError):
            adaptive_initial_reference.verify(value, bad)
        bad = dict(result, partialEventCost={'seconds': '0', 'completePersonalCost': True})
        with self.assertRaises(ValueError):
            adaptive_initial_reference.verify(value, bad)
        bad = dict(result, historicalParity=True)
        with self.assertRaises(ValueError):
            adaptive_initial_reference.verify(value, bad)

    def test_unresolved_cannot_claim_alias(self):
        value = root()
        with self.assertRaises(ValueError):
            adaptive_initial_reference.verify(value, {'id': value['id'], 'status': 'UNRESOLVED_ACTIVE_SEARCH',
                                                       'scope': 'unknown', 'alias': 'G'})
        with self.assertRaises(ValueError):
            adaptive_initial_reference.verify(value, {'id': value['id'], 'status': 'UNRESOLVED_ACTIVE_SEARCH',
                                                       'scope': 'G ranks first'})

    def test_no_question_unique_alias(self):
        proof = {'stop': ['1', '1'], 'asks': {0: ['1/2', '1/2'], 1: ['1', '1']},
                 'terminalIndexTieSet': [500], 'certifiedTarget': 500, 'orderedHistory': [[], []]}
        reference = (Fraction(1), {0: Fraction(1, 2), 1: Fraction(1)}, [500])
        comparator = {'status': 'CERTIFIED_UNIQUE', 'state': {'actor': {'chosen': 500}},
                      'gpa': ['4', '4']}
        with patch.object(adaptive_initial.adaptive, 'Policy') as policy, \
             patch.object(adaptive_initial.adaptive_reference, 'internal', return_value=reference), \
             patch.object(adaptive_initial.g_score, 'evaluate', return_value=comparator):
            policy.return_value.compare.return_value = proof
            result = adaptive_initial.evaluate(root())
        self.assertEqual(result['status'], 'CANDIDATE_NO_QUESTION_ALIAS')
        self.assertEqual((result['alias'], result['target']), ('G', 500))
        self.assertEqual(result['partialEventCost'], {'seconds': '273/20', 'completePersonalCost': False})

    def test_active_and_numerical_mismatch_are_unresolved(self):
        proof = {'stop': ['1', '1'], 'asks': {0: ['2', '2'], 1: ['1', '1']},
                 'terminalIndexTieSet': [500], 'certifiedTarget': 500, 'orderedHistory': [[], []]}
        with patch.object(adaptive_initial.adaptive, 'Policy') as policy, \
             patch.object(adaptive_initial.adaptive_reference, 'internal') as reference:
            policy.return_value.compare.return_value = proof
            reference.return_value = (Fraction(1), {0: Fraction(2), 1: Fraction(1)}, [500])
            self.assertEqual(adaptive_initial.evaluate(root())['status'], 'UNRESOLVED_ACTIVE_SEARCH')
            reference.return_value = (Fraction(1), {0: Fraction(3), 1: Fraction(1)}, [500])
            self.assertEqual(adaptive_initial.evaluate(root())['status'], 'UNRESOLVED_NUMERICAL_DISAGREEMENT')
