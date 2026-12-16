"""Small exact side examples; these do not run the research calculation."""
import copy
import unittest
from fractions import Fraction
from src.design_validation import f3_sides, f3_sides_reference


class F3SideTest(unittest.TestCase):
    def test_same_latent_is_shared_across_two_reports(self):
        prior = {1: (1, 1), 2: (1, 1)}
        channel = {1: {1: (2, 2), 2: (0, 0)}, 2: {1: (0, 0), 2: (2, 2)}}
        display = lambda history: str(history)
        one = f3_sides.side(prior, channel, (1, 2), 1, display, bits=1)
        two = f3_sides.side(prior, channel, (1, 2), 2, display, first=1, bits=1)
        reader = f3_sides_reference.reconstruct(prior, channel, (1, 2), 2, display, first=1, bits=1)
        self.assertEqual(f3_sides_reference.check(two, reader)['status'], 'PASS')
        self.assertEqual(two['joint']['(1, 2)'][1], (0, 0))
        self.assertEqual(two['joint']['(1, 1)'][1], (4, 4))
        self.assertEqual(f3_sides.unresolved_upper(two, one), Fraction())
        bad = copy.deepcopy(reader)
        bad['denominatorExponent'] += 1
        with self.assertRaises(ValueError):
            f3_sides_reference.check(two, bad)

    def test_unknown_display_and_incomplete_channel(self):
        prior = {1: (2, 2)}
        channel = {1: {1: (1, 1), 2: (1, 1)}}
        one = f3_sides.side(prior, channel, (1, 2), 1, lambda x: None if x == (1,) else 'ok', bits=1)
        self.assertGreater(one['unknown'][1], 0)
        with self.assertRaises(ValueError):
            f3_sides.side(prior, {1: {1: (1, 1)}}, (1, 2), 1, lambda x: 'ok', bits=1)
