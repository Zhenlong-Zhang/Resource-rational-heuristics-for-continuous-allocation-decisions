"""Synthetic-only checks for the eight joint screen comparisons."""
import copy
import unittest
from src.design_validation import perturbed_menu, perturbed_menu_reference


def rows(conditions):
    cards = ('E', 'G', 'H', 'L', 'Q', 'N')
    return [{'condition': c, 'variant': v, 'main': m, 'card': card,
             'gpa': [str(i), str(i)], 'seconds': ['1', '1']}
            for c in conditions for v in range(9) for m in range(1, 11)
            for i, card in enumerate(cards)]


class PerturbedMenuTest(unittest.TestCase):
    def test_all_eight_and_independent_joint_check(self):
        base = rows(('C1', 'C2', 'C3', 'C4', 'C5'))
        variants = {'C2-gap': rows(('C2',)), 'C3-gap': rows(('C3',)),
                    'C3-wide': rows(('C3',)), 'C3-both': rows(('C3',))}
        result = perturbed_menu.evaluate(base, variants)
        self.assertEqual(len(result['combinations']), 8)
        self.assertEqual(perturbed_menu_reference.verify(result, base, variants)['status'], 'PASS')
        self.assertFalse(result['combinations'][0]['pointComparisons']['strictAtZero']['allDistinct'])
        bad = copy.deepcopy(result)
        bad['combinations'][0]['pointComparisons']['strictAtZero']['allDistinct'] = True
        with self.assertRaises(ValueError):
            perturbed_menu_reference.verify(bad, base, variants)
        bad = copy.deepcopy(result)
        del bad['combinations'][0]['pointComparisons']['strictAtPoint']
        with self.assertRaises(ValueError):
            perturbed_menu_reference.verify(bad, base, variants)
        bad = copy.deepcopy(result)
        bad['combinations'][0]['menu']['conditions']['C1']['E']['gpa'] = ['99', '99']
        with self.assertRaises(ValueError):
            perturbed_menu_reference.verify(bad, base, variants)

    def test_missing_or_duplicate_inputs_refused(self):
        base = rows(('C1', 'C2', 'C3', 'C4', 'C5'))
        changed = {'C2-gap': rows(('C2',)), 'C3-gap': rows(('C3',)),
                   'C3-wide': rows(('C3',)), 'C3-both': rows(('C3',))}
        missing = dict(changed)
        del missing['C3-both']
        with self.assertRaises(ValueError):
            perturbed_menu.evaluate(base, missing)
        changed['C2-gap'] = changed['C2-gap'][:-1] + [changed['C2-gap'][-7]]
        with self.assertRaises(ValueError):
            perturbed_menu.evaluate(base, changed)

    def test_unresolved_variant_does_not_erase_other_comparisons(self):
        base = rows(('C1', 'C2', 'C3', 'C4', 'C5'))
        changed = {'C2-gap': rows(('C2',))[:-6], 'C3-gap': rows(('C3',)),
                   'C3-wide': rows(('C3',)), 'C3-both': rows(('C3',))}
        result = perturbed_menu.evaluate(base, changed)
        self.assertEqual(sum(c['status'] == 'UNKNOWN' for c in result['combinations']), 4)
        self.assertEqual(perturbed_menu_reference.verify(result, base, changed)['status'], 'PASS')
