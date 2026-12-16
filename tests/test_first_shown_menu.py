"""Synthetic roster and strict-bound tests for first-shown aggregation."""
import copy
import unittest

from src.design_validation import first_shown_menu as menu
from src.design_validation import first_shown_menu_reference as reference


class FirstShownMenuTest(unittest.TestCase):
    def root_rows(self):
        return [{'condition': c, 'variant': v, 'main': m, 'card': card,
                 'gpa': [str(i), str(i)], 'seconds': ['1', '1']}
                for c in ('C1', 'C2', 'C3', 'C4', 'C5') for v in range(9)
                for m in range(1, 11) for i, card in enumerate(('E', 'G', 'H', 'L', 'Q', 'N'))]

    def test_synthetic_full_roster_and_reference(self):
        rows = self.root_rows()
        result = menu.evaluate(rows)
        self.assertEqual(reference.verify(rows, result)['status'], 'PASS')
        self.assertIn('F', result['conditions']['C1'])
        self.assertNotIn('N', result['conditions']['C1'])
        self.assertTrue(result['conditions']['C1']['F']['strictAt0001'])
        result['conditions']['C1']['F']['strictAt0001'] = False
        with self.assertRaises(ValueError):
            reference.verify(rows, result)

    def test_independent_reader_rejects_incomplete_roster(self):
        rows = self.root_rows()
        result = menu.evaluate(rows)
        bad = copy.deepcopy(result)
        del bad['conditions']['C1']
        with self.assertRaises(ValueError):
            reference.verify(rows, bad)
        bad = copy.deepcopy(result)
        del bad['conditions']['C1']['E']
        with self.assertRaises(ValueError):
            reference.verify(rows, bad)
        with self.assertRaises(ValueError):
            reference.verify(rows[:-1] + [rows[-7]], result)

    def test_incomplete_and_duplicate_roots_rejected(self):
        rows = self.root_rows()
        with self.assertRaises(ValueError):
            menu.evaluate(rows[:-1])
        with self.assertRaises(ValueError):
            menu.evaluate(rows + [rows[0]])

    def test_first_display_mapping_and_unresolved(self):
        root = {'id': ['C3', 0, 1], 'orderedPhysical': ['B', 'A']}
        six = {'id': root['id'], 'status': 'CHECKED_CONDITIONAL_ROOT', 'rows': [
            {'condition': 'C3', 'variant': 0, 'main': 1, 'card': card,
             'gpa': ['1', '1'], 'seconds': ['1', '1']}
            for card in ('E', 'G', 'H', 'L', 'Q', 'N')]}
        first = {'schema': 'first-shown-ask-displayed-lower-v1', 'physicalRecipient': 'B',
                 'orderedSlot': 0, 'expectedGPAInterval': ['2', '2'],
                 'expectedMemberSecondsInterval': ['3', '3']}
        result = menu.combine(root, six, first)
        self.assertEqual(result[-1]['gpa'], ['2', '2'])
        bad = dict(first, physicalRecipient='A')
        with self.assertRaises(ValueError):
            menu.combine(root, six, bad)
        bad_six = copy.deepcopy(six)
        bad_six['status'] = 'UNAVAILABLE_UNRESOLVED'
        with self.assertRaises(ValueError):
            menu.combine(root, bad_six, first)
