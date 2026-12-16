"""Synthetic coverage and uncertainty checks for conditional F3 reduction."""
import unittest
from src.design_validation import f3_conditional, f3_conditional_reference


class F3ConditionalTest(unittest.TestCase):
    def test_complete_ideal_and_actual_q_one_remain_separate(self):
        rows = [{'order': order, 'firstReport': report, 'resolvedMass': ['1/100', '1/100'],
                 'weightedGPA': ['-1/100', '-1/100'], 'unknownG': ['0', '0'],
                 'displayUnknownUpper': '0', 'weightedGKnownSeconds': ['0', '0'],
                 'weightedGOneSecondSeconds': ['0', '0']}
                for order in (0, 1) for report in range(1, 101)]
        result = f3_conditional.reduce_shards(rows, lambda x: True, ['-2', '5'])
        self.assertEqual(result['conditionalGPA'], ['-1', '-1'])
        self.assertEqual(result['actualSourceGPA'], ['-2', '5'])
        self.assertIsNone(result['actualTimeUpper'])
        self.assertEqual(result['conditionalKnownSeconds'], ['157/10', '157/10'])
        self.assertEqual(f3_conditional_reference.verify(rows, result, ['-2', '5'])['status'], 'PASS')
        with self.assertRaises(ValueError):
            f3_conditional.reduce_shards(rows[:-1], lambda x: True, ['-2', '5'])
        with self.assertRaises(ValueError):
            f3_conditional.reduce_shards(rows, lambda x: False, ['-2', '5'])

    def test_zero_resolved_mass_has_no_conditional_value(self):
        rows = [{'order': order, 'firstReport': report, 'resolvedMass': ['0', '0'],
                 'weightedGPA': ['0', '0'], 'unknownG': ['0', '0'],
                 'displayUnknownUpper': '1/100', 'weightedGKnownSeconds': ['0', '0'],
                 'weightedGOneSecondSeconds': ['0', '0']}
                for order in (0, 1) for report in range(1, 101)]
        self.assertIsNone(f3_conditional.reduce_shards(rows, lambda x: True, ['0', '1'])['conditionalGPA'])
