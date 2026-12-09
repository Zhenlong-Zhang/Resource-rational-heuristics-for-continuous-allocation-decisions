"""Synthetic three-card identities and tariff checks."""
import unittest
from src.design_validation.strategy_cards import cheap_card_costs
from test_ask_each_g import root


class CheapCardCostsTest(unittest.TestCase):
    def test_three_cards(self):
        result = cheap_card_costs.evaluate(root())
        self.assertEqual([row['card'] for row in result['rows']], ['E', 'H', 'L'])
        self.assertEqual([row['index'] for row in result['rows']], [500, 0, 1000])
        for row in result['rows']:
            self.assertEqual(row['ledger']['counts']['common_execution'], 1)
        self.assertEqual(result['rows'][0]['ledger']['knownSeconds'], '73/20')
        for row in result['rows'][1:]:
            self.assertEqual(row['ledger']['knownSeconds'], '32/5')
            self.assertEqual(row['ledger']['symbols'], {'abs': 1, 'local_access': 1, 'native_select': 1})
