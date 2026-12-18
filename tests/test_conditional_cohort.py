"""Verify missing comparison and roster handling for extensible cohorts."""
import unittest
from src.design_validation.conditional_cohort import evaluate, change
from src.design_validation.conditional_cohort_reference import verify


class TestCohort(unittest.TestCase):
    def test_missing_is_unknown(self):
        row = {'setting_id':'C3|70|18|2|1/10|155', 'modes':{'joint':None, 'one_second':None}}
        result = evaluate([row], [row['setting_id']])
        self.assertIsNone(result['representative'])
        self.assertEqual(result['rows'][0]['modes']['joint']['state'], 'UNKNOWN')
        self.assertEqual(verify([row], [row['setting_id']], result), 'PASS')
        result['rows'].append(result['rows'][0])
        with self.assertRaises(ValueError):
            verify([row], [row['setting_id']], result)
        with self.assertRaises(ValueError):
            evaluate([row], [])
        self.assertLess(change('C3|70|18|2|1/10|155'), change('C3|70|18|1|1/10|155'))
