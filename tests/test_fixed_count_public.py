"""Small ideal-law checks for conditional fixed-count upper bounds."""
import unittest
from src.design_validation import fixed_count_bounds as p, fixed_count_bounds_reference as r


class TestFixedCount(unittest.TestCase):
    def test_two_point_ideal_law(self):
        d = 2**160
        def vector(a, b):
            return [[x, x] for x in [a, b] + [0]*98]
        law = {'dyadicDenominator': d, 'evaluatorOnly': {
            'prior': [vector(d//2, d//2), vector(d//4, 3*d//4)],
            'channel': [vector(3*d//4, d//4), vector(d//4, 3*d//4)] +
                       [vector(d, 0) for _ in range(98)]}}
        task = dict(alpha=.5, loss_multiplier=2, gpa_baseline=3.5, gpa_scale=.03,
                    allocation_denominator=1000, total_millihours=3250, cost_millihours=150)
        result = p.produce(task, law)
        self.assertEqual(result, r.reconstruct(task, law))
        self.assertEqual(set(result), {'1', '3', '4', '5'})
