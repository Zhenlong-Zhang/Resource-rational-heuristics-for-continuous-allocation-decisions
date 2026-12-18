"""Complete synthetic census retains unknown without false exclusion."""
import unittest
from src.design_validation import factor_census, factor_census_reference


class CensusTest(unittest.TestCase):
    def test_complete_unknown(self):
        labels = {c: {'state': 'UNKNOWN'} for c in ('E','G','H','L','Q','F')}
        ids2 = ['c2-'+str(i) for i in range(1440)]
        ids3 = ['c3-'+str(i) for i in range(3360)]
        c2 = [{'setting_id': i, 'labels': labels} for i in ids2]
        c3 = [{'setting_id': i, 'labels': labels} for i in ids3]
        fixed = {c: labels for c in ('C1','C4','C5')}
        args = (fixed, c2, c3, ids2, ids3)
        result = factor_census.census(*args)
        self.assertEqual(result['unrestrictedPairCounts']['UNKNOWN'], 4838400)
        factor_census_reference.validate(result, *args)
        with self.assertRaises(ValueError):
            factor_census.census(fixed, c2[:-1], c3, ids2, ids3)
