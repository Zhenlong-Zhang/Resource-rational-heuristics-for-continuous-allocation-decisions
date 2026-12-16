"""Synthetic first-shown mapping and independent-reader checks."""
from copy import deepcopy
import unittest

from src.design_validation import first_shown, first_shown_reference


def root(order):
    return {'id': ['synthetic-first-shown', 0, 1], 'orderedPhysical': order,
            'task': {'total_millihours': 52000, 'cost_millihours': 250,
                     'allocation_denominator': 1000, 'alpha': .5, 'loss_multiplier': 2,
                     'gpa_baseline': 2.0, 'gpa_scale': .1, 'report_width': 10.0},
            'logsHex': [[float(-abs(n-centre)/10).hex() for n in range(100)]
                        for centre in (30, 70)],
            'display': {'root': ['40.0', '60.0'], 'orderEquivalent': True,
                        'singleReport': [['30.0']*50 + ['70.0']*50,
                                         ['20.0']*50 + ['80.0']*50]}}


class FirstShownTest(unittest.TestCase):
    def test_both_physical_orders_and_independent_math(self):
        for order in (['A', 'B'], ['B', 'A']):
            with self.subTest(order=order):
                source = root(order)
                result = first_shown.evaluate(source)
                self.assertEqual((result['orderedSlot'], result['physicalRecipient']), (0, order[0]))
                self.assertEqual(result['remainingBudget'], 51750)
                self.assertEqual((result['rows'][0]['target'], result['rows'][-1]['target']),
                                 (1000, 0))
                self.assertEqual(result['rows'][0]['ledger']['counts']['request_execution'], 1)
                self.assertEqual(first_shown_reference.check(source, result)['reports'], 100)
                for field, value in [('physicalRecipient', order[1]), ('orderedSlot', 1)]:
                    bad = deepcopy(result)
                    bad[field] = value
                    with self.assertRaises(ValueError):
                        first_shown_reference.check(source, bad)
                bad = deepcopy(result)
                bad['rows'][0]['ledger']['counts']['compare'] += 1
                with self.assertRaises(ValueError):
                    first_shown_reference.check(source, bad)
                bad = deepcopy(result)
                bad['rows'][0]['massInterval'] = ['2', '3']
                with self.assertRaises(ValueError):
                    first_shown_reference.check(source, bad)
