"""Fixed-two controller accounting and physical ordering."""
from fractions import Fraction
import unittest
from src.design_validation.strategy_cards.q_controller import controllers


class QControllerTest(unittest.TestCase):
    def test_orders_and_cost(self):
        first, second = controllers(['B', 'A'], 10000, 250)
        self.assertEqual(first['physicalQuestionOrder'], ['B', 'A'])
        self.assertEqual(second['physicalQuestionOrder'], ['A', 'B'])
        for row in (first, second):
            self.assertEqual(Fraction(row['knownSeconds']), Fraction(54, 5))
            self.assertEqual(row['symbols'], {'random_order_half': 1, 'store': 2, 'local_access': 2})
            self.assertEqual(row['remainingBudget'], 9500)
            self.assertEqual(row['weight'], '1/2')

    def test_reject_unaffordable(self):
        with self.assertRaises(ValueError):
            controllers(['A', 'B'], 500, 250)
