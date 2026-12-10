"""Check exact covariance decompositions and their independent arithmetic."""
import copy
import unittest

from src.design_validation.high_price_covariance import decompose_nine, decompose_schedule
from src.design_validation.high_price_covariance_reference import verify_nine, verify_schedule


def root(x, y):
    return {'q': ['1', '1'], 'a': [str(x), '1'], 'b': [str(y), '1'],
            'c': [str(x * x), '1'], 'd': [str(x * y), '1']}


class CovarianceTests(unittest.TestCase):
    def setUp(self):
        self.roots = [root(1, 0), root(2, 1)] * 5
        self.slope = ['1', '1']

    def test_schedule_and_nine(self):
        result = decompose_schedule(self.roots, self.slope)
        self.assertTrue(verify_schedule(self.roots, self.slope, result))
        self.assertEqual(result['fields']['slopeBetween'], ['1', '1'])
        self.assertEqual(result['fields']['slopeWithin'], ['0', '1'])
        inputs = [{'roots': self.roots, 'slope': self.slope}] * 9
        nine = decompose_nine(inputs)
        self.assertTrue(verify_nine(inputs, nine))
        self.assertEqual(nine['mean_fields'], result['fields'])
        altered = copy.deepcopy(nine)
        altered['mean_fields']['slope'] = ['0', '1']
        with self.assertRaises(ValueError):
            verify_nine(inputs, altered)

    def test_zero_mass_and_missing_event(self):
        zero = {k: ['0', '1'] for k in 'qabcd'}
        roots = [zero] + [root(1 + i % 2, 0) for i in range(9)]
        result = decompose_schedule(roots, ['0', '1'])
        self.assertEqual(result['zero_weight_roots'], [0])
        self.assertIsNone(result['fields']['gapGivenY1'])
        self.assertTrue(verify_schedule(roots, ['0', '1'], result))

    def test_rejections(self):
        with self.assertRaises(ValueError):
            decompose_schedule([root(1, 0)] * 10, ['0', '1'])
        with self.assertRaises(ValueError):
            decompose_schedule(self.roots, ['0', '1'])
        with self.assertRaises(ValueError):
            decompose_nine([])
        roots = copy.deepcopy(self.roots)
        roots[0]['q'] = ['0', '1']
        with self.assertRaises(ValueError):
            decompose_schedule(roots, self.slope)


if __name__ == '__main__':
    unittest.main()
