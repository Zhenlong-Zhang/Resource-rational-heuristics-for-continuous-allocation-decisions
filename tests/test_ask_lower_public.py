"""Focused synthetic checks; no historical roots or policy draws."""
from copy import deepcopy
import unittest

from src.design_validation.strategy_cards import ask_lower, ask_lower_reference


def root(order):
    return {'id': ['synthetic', 0, 1], 'orderedPhysical': order,
            'task': {'total_millihours': 52000, 'cost_millihours': 250,
                     'allocation_denominator': 1000, 'alpha': .5, 'loss_multiplier': 2,
                     'gpa_baseline': 2.0, 'gpa_scale': .1, 'report_width': 10.0},
            'logsHex': [[float(-abs(n-centre)/10).hex() for n in range(100)]
                        for centre in (30, 70)],
            'display': {'root': ['40.0', '60.0'], 'orderEquivalent': True,
                        'singleReport': [['30.0']*50+['70.0']*50,
                                         ['20.0']*50+['80.0']*50]}}


class AskLowerTest(unittest.TestCase):
    def test_physical_a_and_reader(self):
        for order, slot, targets in ((['A', 'B'], 0, (1000, 0)),
                                     (['B', 'A'], 1, (0, 1000))):
            with self.subTest(order=order):
                source = root(order)
                result = ask_lower.evaluate(source)
                self.assertEqual(result['orderedSlot'], slot)
                self.assertEqual(result['remainingBudget'], 51750)
                self.assertEqual(len(result['rows']), 100)
                self.assertEqual((result['rows'][0]['target'], result['rows'][-1]['target']), targets)
                self.assertEqual(result['dyadicDenominator'], 2**160)
                self.assertEqual(ask_lower_reference.check(source, result)['reports'], 100)
                bad = deepcopy(result)
                bad['rows'][0]['target'] = 500
                with self.assertRaises(ValueError):
                    ask_lower_reference.check(source, bad)
                bad = deepcopy(result)
                bad['rows'][0]['weightedGPAInterval'] = ['1000000', '1000001']
                with self.assertRaises(ValueError):
                    ask_lower_reference.check(source, bad)
                bad = deepcopy(result)
                bad['rows'][0]['weightedGPAInterval'] = ['-1000000', '1000000']
                with self.assertRaises(ValueError):
                    ask_lower_reference.check(source, bad)
                bad = deepcopy(result)
                bad['scope'] = 'historical parity'
                with self.assertRaises(ValueError):
                    ask_lower_reference.check(source, bad)

    def test_tie_and_grant(self):
        self.assertEqual(ask_lower.target(['40.0', '40.0']), 500)
        tie, strict = ask_lower.ledger(500), ask_lower.ledger(1000)
        self.assertEqual(tie['counts']['read_scalar'], 8)
        self.assertEqual(tie['counts']['request_execution'], 1)
        self.assertEqual(strict['counts']['compare'], tie['counts']['compare'] + 1)
        self.assertEqual(tie['symbols'], {'store': 1, 'abs': 1, 'local_access': 1, 'native_select': 1})

    def test_reject_unmodeled_debits(self):
        for budget, fee in ((250, 250), (249, 250), (1000, 0)):
            source = root(['A', 'B'])
            source['task'].update(total_millihours=budget, cost_millihours=fee)
            with self.assertRaises(ValueError):
                ask_lower.evaluate(source)
