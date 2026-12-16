"""Synthetic checks for F1 event identity and PI directed utility bounds."""
from fractions import Fraction as F
from pathlib import Path
import tempfile
import unittest
from src.design_validation import (ideal_comparison, ideal_comparison_reference, ideal_f1, ideal_f1_reference,
                                   perfect_information_bound, perfect_information_reference)
from src.design_validation import f3_stream, f3_stream_reference


class F1AndPITest(unittest.TestCase):
    def test_f1_event_preserves_slot_and_same_latent(self):
        scale = 1 << 160
        prior = [{1: (scale//2, scale//2), 2: (scale//2, scale//2)} for _ in range(2)]
        channel = {1: {50: (scale, scale)}, 2: {50: (0, 0)}}
        root = {'display': {'root': ['4.0', '6.0'],
                            'singleReport': [['5.0']*100, ['7.0']*100]}}
        asked, other = ideal_f1.event(root, prior, channel, 1, 50)
        self.assertEqual(asked['firstReport'], 50)
        self.assertEqual(other['firstReport'], None)
        ledger = {'pathStatus': 'complete-actor-path', 'knownSeconds': '1', 'oneSecondMemberSeconds': '2'}
        evaluate = lambda a, b: {'index': 500, 'ledger': ledger}
        check = lambda a, b, result: result
        payoff = lambda slot, need, index: (F(need), F(need))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'events.jsonl'
            output = f3_stream.produce(asked, other, 1, 50, evaluate, payoff, path)
            self.assertEqual(f3_stream_reference.receive(asked, other, 1, 50, path, output, check, payoff)['status'],
                             'PASS_PARTIAL')

    def test_f1_reduction_cost_and_missing(self):
        events = [{'order': slot, 'firstReport': report, 'resolvedMass': ['1/100', '1/100'],
                   'weightedGPA': ['1/100', '1/100'], 'unknownG': ['0', '0'],
                   'displayUnknownUpper': '0', 'weightedGKnownSeconds': ['0', '0'],
                   'weightedGOneSecondSeconds': ['0', '0']}
                  for slot in (0, 1) for report in range(1, 101)]
        result = ideal_f1.reduce_events(events, ['0', '5'])
        self.assertEqual(result['conditionalGPA'], ['1', '1'])
        self.assertEqual(result['conditionalKnownSeconds'], ['59/10', '59/10'])
        self.assertEqual(result['actualSourceGPA'], ['0', '5'])
        self.assertIsNone(result['actualTimeUpper'])
        self.assertEqual(ideal_f1_reference.verify(events, result, ['0', '5'])['status'], 'PASS')
        with self.assertRaises(ValueError):
            ideal_f1.reduce_events(events[:-1], ['0', '5'])

    def test_pi_utility_outer_contains_independent(self):
        low, high = perfect_information_bound.utility_table(178500, max_index=10, needs=(1, 99))
        for index in (0, 1, 10):
            for column, need in enumerate((1, 99)):
                lo, hi = perfect_information_reference.endpoints(178500, index, need)
                self.assertLessEqual(F(int(low[index, column]), 1 << 32), F(lo, 1 << 48))
                self.assertGreaterEqual(F(int(high[index, column]), 1 << 32), F(hi, 1 << 48))

    def test_conditional_comparison_keeps_directed_bounds(self):
        values = {'F1': ['1', '2'], 'Q': ['3', '4'], 'F3': ['5', '6'],
                  'PI4': ['1', '5/2'], 'PI5': ['1', '3']}
        result = ideal_comparison.compare(values)
        self.assertEqual(ideal_comparison_reference.verify(values, result)['status'], 'PASS')
        self.assertTrue(result['rows'][0]['strictlyLess'])
        self.assertFalse(result['rows'][3]['strictlyLess'])
        self.assertEqual((result['rows'][4]['left'], result['rows'][4]['right']), ('Q', 'F3'))
        self.assertTrue(result['rows'][4]['strictlyLess'])
        higher_q = dict(values, Q=['7', '8'])
        self.assertTrue(ideal_comparison.compare(higher_q)['rows'][4]['strictlyGreater'])
        result['rows'][0]['strictlyLess'] = False
        with self.assertRaises(ValueError):
            ideal_comparison_reference.verify(values, result)
