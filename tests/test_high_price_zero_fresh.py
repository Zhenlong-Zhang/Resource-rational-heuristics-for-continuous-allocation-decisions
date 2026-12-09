import copy
import unittest

from src.design_validation import high_price_zero_fresh as fresh


def roots():
    cdf = [float(x).hex() for x in ([0.25, 0.5] + [1.0] * 98)]
    return [dict(condition=c, variant=v, main=m, budgetMillihours=1000,
                 firstLogical='A' if m % 2 else 'B', cdfA=cdf[:], cdfB=cdf[:],
                 initialAsk=0, index=500)
            for c in ('C1', 'C3') for v in range(9) for m in range(1, 11)]


class FreshProjectionTests(unittest.TestCase):
    def test_exact_zero_and_independent_projection(self):
        result = fresh.calculate(roots(), source_identity='synthetic test fixture')
        self.assertFalse(result['historicalParityEstablished'])
        self.assertFalse(result['inputProvenanceIndependentlyEstablished'])
        self.assertEqual(len(result['schedules']), 18)
        self.assertEqual(result['conditionMeanSlopes'], {'C1': ['0', '1'], 'C3': ['0', '1']})
        for row in result['schedules']:
            self.assertEqual(row['slope'], ['0', '1'])
            self.assertEqual(row['status'], 'defined')
            self.assertGreater(int(row['denominator'][0]), 0)

    def test_refuses_incomplete_duplicate_and_nonhalf_decisions(self):
        source = roots()
        cases = [source[:-1], source[:-1] + [source[0]]]
        for field, value in [('index', 499), ('initialAsk', 1), ('main', True)]:
            changed = copy.deepcopy(source)
            changed[0][field] = value
            cases.append(changed)
        for case in cases:
            with self.subTest(case=case[0]):
                with self.assertRaises(ValueError):
                    fresh.calculate(case, source_identity='test')
        with self.assertRaises(ValueError):
            fresh.calculate(source, source_identity=' ')

    def test_refuses_undefined_variance_and_invalid_cdf(self):
        source = roots()
        for root in source:
            root['cdfA'] = [1.0.hex()] * 100
            root['cdfB'] = [1.0.hex()] * 100
        with self.assertRaises(ValueError):
            fresh.calculate(source, source_identity='degenerate')
        source = roots()
        source[0]['cdfA'][0] = 'not-a-cdf'
        with self.assertRaises(ValueError):
            fresh.calculate(source, source_identity='invalid')


if __name__ == '__main__':
    unittest.main()
