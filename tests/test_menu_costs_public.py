"""Verify exact interval winner regions, roster and independent reduction."""
import copy
from fractions import Fraction
import unittest

from src.design_validation.strategy_cards import menu_costs as p, menu_costs_reference as r


class MenuCostsTest(unittest.TestCase):
    def test_open_closed_and_zero(self):
        a = ((Fraction(1), Fraction(1)), (Fraction(1), Fraction(1)))
        b = ((Fraction(), Fraction()), (Fraction(), Fraction()))
        self.assertEqual(p.strict_region(a, [b], Fraction(1)),
                         {'lower': '0', 'lowerOpen': False, 'upper': '1', 'upperOpen': True})
        self.assertIsNone(p.strict_region(b, [b], Fraction(1)))
        self.assertEqual(p.strict_region(b, [a], Fraction(2)),
                         {'lower': '1', 'lowerOpen': True, 'upper': '2', 'upperOpen': False})

    def test_full_roster_and_reader(self):
        rows = [{'condition': c, 'variant': v, 'main': m, 'card': card,
                 'gpa': [str(i), str(i)], 'seconds': ['1', '1']}
                for c in p.CONDITIONS for v in range(9) for m in range(1, 11)
                for i, card in enumerate(p.CARDS)]
        result = p.evaluate(rows)
        self.assertEqual(r.verify(rows, result)['status'], 'PASS')
        self.assertTrue(result['conditions']['C1']['N']['strictAtZero'])
        changed = copy.deepcopy(result)
        changed['conditions']['C1']['N']['strictAtZero'] = False
        with self.assertRaises(ValueError):
            r.verify(rows, changed)
        with self.assertRaises(ValueError):
            p.evaluate(rows[:-1])


if __name__ == '__main__':
    unittest.main()
