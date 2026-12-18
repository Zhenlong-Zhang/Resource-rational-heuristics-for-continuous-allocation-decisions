"""Check strict price boundaries and malformed conditional comparison rosters."""
import unittest
from src.design_validation.conditional_control import CARDS, CONDITIONS, WINNERS, calculate
from src.design_validation.conditional_control_reference import check


class TestConditionalControl(unittest.TestCase):
    def test_complete_and_rejection(self):
        rows = [{'condition': c, 'winner': WINNERS[c], 'rival': rival, 'state': 'COMPLETE',
                 'gpaLower': '1', 'timeUpper': '2'}
                for c in CONDITIONS for rival in CARDS if rival != WINNERS[c]]
        result = calculate(rows, 'joint')
        self.assertEqual(check(rows, 'joint', result), 'PASS')
        with self.assertRaises(ValueError):
            calculate(rows[:-1], 'joint')
