"""Software-only paid schedule reduction tests; no policy draw."""
import copy
import unittest

from src.design_validation import fresh_paid_folds, fresh_paid_trajectory


def synthetic_groups():
    groups = []
    for main in range(1, 11):
        for rep in range(1, 11):
            endpoints = []
            for price in fresh_paid_trajectory.ALLOWED['C3']:
                endpoints.append({'coordinates': {'condition': 'C3', 'variant': 0, 'main': main, 'replicate': rep},
                                  'price': price, 'historicalEqualityClaim': False, 'status': 'eligible',
                                  'latentDisplayed': [10 + main, 10], 'logicalToDisplayed': ['A', 'B'],
                                  'initialBudgetMillihours': 1000,
                                  'remainingBudgetMillihours': 900, 'terminal': {'index': main},
                                  'higherNeedShareNumerator': main, 'higherNeedShareDenominator': 1000})
            groups.append({'historicalEqualityClaim': False, 'binding': {'rootScientificSHA256': '0' * 64},
                           'endpoints': endpoints})
    return groups


class FreshPaidFoldTest(unittest.TestCase):
    def test_complete_synthetic_schedule(self):
        result = fresh_paid_folds.reduce_schedule('C3', 0, list(range(1, 11)), synthetic_groups())
        self.assertEqual(len(result['fragments']), 5)
        self.assertTrue(all(len(f['rows']) == 100 and f['fold']['defined'] for f in result['fragments']))
        self.assertFalse(result['historicalEquivalence'])

    def test_mixed_or_unavailable_group_rejected(self):
        groups = synthetic_groups()
        bad = copy.deepcopy(groups)
        bad[0]['endpoints'][0]['coordinates']['main'] = 9
        with self.assertRaises(ValueError):
            fresh_paid_folds.reduce_schedule('C3', 0, list(range(1, 11)), bad)
        bad = copy.deepcopy(groups)
        bad[0]['endpoints'][0]['latentDisplayed'] = [55, 10]
        with self.assertRaises(ValueError):
            fresh_paid_folds.reduce_schedule('C3', 0, list(range(1, 11)), bad)
        bad = copy.deepcopy(groups)
        bad[0]['endpoints'][0]['status'] = 'unavailable'
        with self.assertRaises(ValueError):
            fresh_paid_folds.reduce_schedule('C3', 0, list(range(1, 11)), bad)

    def test_c5_low_price_policy_identity_is_retained(self):
        groups = synthetic_groups()
        for group in groups:
            for endpoint in group['endpoints']:
                endpoint['coordinates']['condition'] = 'C5'
                if endpoint['price'] == 'rho_0.001':
                    endpoint['policyIdentity'] = 'current-source-not-historical-or-adopted-saved-policy'
        result = fresh_paid_folds.reduce_schedule('C5', 0, list(range(1, 11)), groups)
        low = next(item for item in result['fragments'] if item['price'] == 'rho_0.001')
        self.assertEqual(low['rows'][0]['policyIdentity'], 'current-source-not-historical-or-adopted-saved-policy')
        del next(endpoint for endpoint in groups[0]['endpoints'] if endpoint['price'] == 'rho_0.001')['policyIdentity']
        with self.assertRaises(ValueError):
            fresh_paid_folds.reduce_schedule('C5', 0, list(range(1, 11)), groups)


if __name__ == '__main__':
    unittest.main()
