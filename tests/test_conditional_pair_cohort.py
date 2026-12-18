"""Preserve both condition identities and unknown outcomes."""
import unittest
from src.design_validation import conditional_pair_cohort as p, conditional_pair_cohort_reference as r


class PairTest(unittest.TestCase):
    def test_distinct_c2_with_same_c3(self):
        c3='C3|70|18|2|1/10|155'
        ids=['C2|40|2|6|1/2|135||'+c3, 'C2|40|2|6|6/5|150||'+c3]
        rows=[{'setting_id':s,'modes':{'joint':None,'one_second':None}} for s in ids]
        result=p.evaluate(rows,ids)
        self.assertEqual(len(result['rows']),2)
        self.assertTrue(all(x['modes']['joint']['state']=='UNKNOWN' for x in result['rows']))
        self.assertEqual(r.verify(rows,ids,result),'PASS')
        with self.assertRaises(ValueError):
            p.evaluate(rows,ids[:1])
