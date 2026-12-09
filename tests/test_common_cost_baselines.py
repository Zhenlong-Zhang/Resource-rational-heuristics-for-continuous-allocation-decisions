"""Software fixtures for the scalar G actor and its symbolic tariff."""
import copy
from fractions import Fraction
import unittest

from src.design_validation.strategy_cards.common_cost_baselines import (
    KNOWN_SECONDS, UNKNOWN_OPERATIONS, decide_g, price_g_trace,
)


class CommonCostBaselinesTest(unittest.TestCase):
    def test_equal_displays_and_response(self):
        actor = decide_g('10.0', '10.0', 1000, 1.0, 'root')
        self.assertEqual(actor['chosen'], 500)
        self.assertEqual(actor['actorStatus'], 'candidate')
        self.assertIs(actor['zero'], True)
        ledger = price_g_trace(actor)
        self.assertEqual(ledger['eventCounts']['common_execution'], 1)
        self.assertEqual(ledger['pathStatus'], 'complete-actor-path')
        self.assertEqual(Fraction(ledger['oneSecondMemberSeconds']),
                         Fraction(ledger['knownSeconds']) + sum(ledger['symbolicUnknownSeconds'].values()))
        self.assertLessEqual(set(ledger['symbolicUnknownSeconds']), UNKNOWN_OPERATIONS)

    def test_reject_unsupported(self):
        for args in (('0.9', '10.0', 1000, 1), ('100.1', '10.0', 1000, 1),
                     ('10', '10.0', 1000, 1), ('10.0', '10.0', 0, 1),
                     ('10.0', '10.0', True, 1), ('10.0', '10.0', 1000, 0),
                     ('10.0', '10.0', 1000, float('nan'))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                decide_g(*args)

    def test_bad_tariff(self):
        actor = decide_g('10.0', '12.0', 1000, 1.0)
        duplicate = copy.deepcopy(actor)
        duplicate['events'][1]['id'] = duplicate['events'][0]['id']
        with self.assertRaises(ValueError):
            price_g_trace(duplicate)
        unknown = copy.deepcopy(actor)
        unknown['events'][0]['operation'] = unknown['events'][0]['coefficientId'] = 'unknown'
        with self.assertRaises(ValueError):
            price_g_trace(unknown)

    def test_tariffs_disjoint(self):
        self.assertFalse(set(KNOWN_SECONDS) & UNKNOWN_OPERATIONS)
        self.assertEqual(KNOWN_SECONDS['common_execution'], '53/20')
        self.assertIn('native_select_lower', UNKNOWN_OPERATIONS)
