"""Check saved-fit dispersion, independent arithmetic and numerical bounds."""
import copy
import unittest
from fractions import Fraction

from src.design_validation.high_price_variance import calculate, _round_half_even, _sqrt_interval
from src.design_validation.high_price_variance_reference import verify


def fixture():
    return [{'replicateId': r, 'displayReplicateIndex': r-1, 'variant': v, 'status': 'defined',
             'reason': None, 'eligibleMains': list(range(1, 11)), 'tieMains': [],
             'slope': [str(1 if r == 3 and v == 0 else 0), '1']}
            for r in (2, 3) for v in range(9)]


class VarianceTests(unittest.TestCase):
    def test_half_even_and_sqrt_boundaries(self):
        self.assertEqual(_round_half_even(Fraction(-1, 2000000), 6), '0.000000')
        self.assertEqual(_round_half_even(Fraction(-3, 2000000), 6), '-0.000002')
        self.assertEqual(_sqrt_interval(Fraction(1, 4), Fraction(1, 4))['display9'], '0.500000000')
        midpoint = Fraction(1000001, 2000000) ** 2
        self.assertEqual(_sqrt_interval(midpoint, midpoint)['display6'], '0.500000')
        midpoint = Fraction(1000003, 2000000) ** 2
        self.assertEqual(_sqrt_interval(midpoint, midpoint)['display6'], '0.500002')
    def test_pairwise_independent_reader(self):
        fits = fixture()
        result = calculate(fits, range(2, 4))
        self.assertTrue(verify(fits, result, range(2, 4)))
        self.assertEqual(result['components']['meanS2']['estimate'], ['1', '18'])
        self.assertEqual(result['components']['varianceM']['estimate'], ['1', '162'])
        result['components']['betweenIID']['estimate'] = ['1', '1']
        with self.assertRaises(ValueError):
            verify(fits, result, range(2, 4))

    def test_signed_cross_schedule_covariance(self):
        fits = fixture()
        for row in fits:
            if row['variant'] == 1 and row['replicateId'] == 3:
                row['slope'] = ['-1', '1']
            if row['variant'] == 2 and row['replicateId'] == 3:
                row['slope'] = ['1', '1']
        value = calculate(fits, range(2, 4))
        self.assertLess(Fraction(*map(int, value['covariance'][0][1]['estimate'])), 0)
        self.assertGreater(Fraction(*map(int, value['covariance'][0][2]['estimate'])), 0)
        self.assertTrue(verify(fits, value, range(2, 4)))

    def test_rejections(self):
        base = fixture()
        cases = [base[:-1], base + [base[0]], copy.deepcopy(base), copy.deepcopy(base), copy.deepcopy(base), copy.deepcopy(base)]
        cases[2][0]['status'] = 'undefined'
        cases[3][0]['slope'] = ['2', '4']
        cases[4][0]['eligibleMains'] = [1]
        del cases[5][0]['reason']
        for fits in cases:
            with self.subTest(fits=fits), self.assertRaises(ValueError):
                calculate(fits, range(2, 4))
            with self.assertRaises(ValueError):
                verify(fits, {}, range(2, 4))

    def test_signed_floor_and_negative_iid_candidate(self):
        fits = fixture()
        for row in fits:
            row['slope'] = ['-1', '3'] if row['variant'] == 0 and row['replicateId'] == 2 else ['0', '1']
        out = calculate(fits, range(2, 4))
        self.assertTrue(verify(fits, out, range(2, 4)))
        self.assertGreater(int(out['maxAbsInteger']), 10**24//3)
        # Symmetric opposite vectors have zero sample mean, but positive noise.
        fits[9]['slope'] = ['1', '3']
        out = calculate(fits, range(2, 4))
        self.assertLess(Fraction(*map(int, out['components']['betweenIID']['estimate'])), 0)
        self.assertTrue(verify(fits, out, range(2, 4)))
