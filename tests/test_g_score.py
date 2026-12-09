"""Synthetic independently checked fixed-G root."""
import unittest
from src.design_validation.strategy_cards import g_score
from test_ask_each_g import root


class GScoreTest(unittest.TestCase):
    def test_unique_root(self):
        value = root()
        value['display']['root'] = ['10.0', '10.0']
        result = g_score.evaluate(value)
        self.assertEqual(result['status'], 'CERTIFIED_UNIQUE')
        self.assertEqual(result['state']['actor']['chosen'], 500)
        self.assertEqual(result['traceCheck']['status'], 'PASS_TRACE_AND_COST_ARITHMETIC_ONLY')
