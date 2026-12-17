"""Synthetic exact-grid, duration and unknown-handling checks."""
import copy
import json
from pathlib import Path
import unittest
from fractions import Fraction as F
from src.design_validation import (optimization_grid, optimization_grid_reference, optimization_roots,
                                   optimization_screen, optimization_timing)


def rows(conditions):
    winners = {'C1': 'E', 'C2': 'G', 'C3': 'Q', 'C4': 'L', 'C5': 'N'}
    cards = ('E', 'G', 'H', 'L', 'Q', 'N')
    return [{'condition': c, 'variant': v, 'main': m, 'card': card,
             'gpa': ['10', '10'] if card == winners[c] else ['0', '0'],
             'known': ['1', '1'], 'unknownCount': ['1', '1']}
            for c in conditions for v in range(9) for m in range(1, 11) for card in cards]


class OptimizationGridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recipe = json.loads((Path(__file__).resolve().parents[1] / 'configs/optimization_grid.json').read_text())

    def envelope(self, setting, conditions):
        return {'setting': setting, 'rows': rows(conditions), 'bindingSHA256': 'synthetic-'+setting}

    def test_frozen_35_and_duration_cost(self):
        specs = optimization_roots.specifications(self.recipe)
        self.assertEqual(len(specs), 35)
        self.assertEqual(specs['C2-d40']['centres'], [40, 80])
        self.assertEqual(specs['C3-d30-s24']['centres'], [45, 75])
        self.assertEqual(optimization_timing.at_duration(rows(('C1',))[:1], '1/2')[0]['seconds'], ['3/2', '3/2'])
        bad = copy.deepcopy(self.recipe)
        bad['c2_gaps'].pop()
        with self.assertRaises(ValueError):
            optimization_roots.specifications(bad)

    def test_exact_points_all_assignments_and_identity(self):
        a = self.envelope('fixed-C1-C4-C5', ('C1', 'C4', 'C5'))
        b = self.envelope('C2-d40', ('C2',))
        c = self.envelope('C3-d30-s24', ('C3',))
        result = optimization_grid.evaluate(a, b, c, 'C2-d40', 'C3-d30-s24', '1', self.recipe,
                                            lambda x: x['bindingSHA256'].startswith('synthetic-'))
        screen = result['result']
        self.assertEqual(len(screen['assignmentAudit']), 720)
        self.assertTrue(screen['pointComparisons']['decimal_0.001']['allDistinct'])
        self.assertNotEqual(screen['pointComparisons']['decimal_0.001']['price'],
                            screen['pointComparisons']['binary64_0.001']['price'])
        self.assertTrue(any(x['fullBand'] == [True, True] for x in screen['certifiedAssignments']))
        self.assertEqual(screen['sharedDurationBoxCheck']['status'], 'CHECKED_CONDITIONAL')
        self.assertTrue(any(x['fullRectangle'] == [True, True]
                            for x in screen['sharedDurationBox']['certificates']))
        with self.assertRaises(ValueError):
            optimization_grid.evaluate(a, b, c, 'C2-d50', 'C3-d30-s24', '1', self.recipe, lambda x: True)
        with self.assertRaises(ValueError):
            optimization_grid.evaluate(a, b, c, 'C2-d40', 'C3-d30-s24', '3/4', self.recipe, lambda x: True)

    def test_incomplete_cannot_claim_global_selection(self):
        result = optimization_grid.rank([], self.recipe, 0)
        self.assertEqual(result['status'], 'PARTIAL_UNKNOWN')
        self.assertIsNone(result['bestCertifiedReachFrom0001'])
        self.assertTrue(result['unresolvedCompetitorsRemain'])

    def test_exact_endpoint_and_complete_conditional_ranking(self):
        region = optimization_screen.region([(F(1, 1000), F(1), 'C1', 'E', 'G')])
        self.assertEqual(region['upper'], '1/1000')
        self.assertTrue(region['upperOpen'])
        self.assertNotEqual(F(1, 1000), F.from_float(.001))
        specs = optimization_roots.specifications(self.recipe)
        entry = {'assignment': dict(zip(('C1', 'C2', 'C3', 'C4', 'C5'), ('E', 'G', 'Q', 'L', 'F'))),
                 'fullBand': [True, True], 'minimumMargins': ['1/10', '1/10'],
                 'region': {'lower': '0', 'lowerOpen': False, 'upper': '1/100', 'upperOpen': False},
                 'reachFrom0001': {'upper': '1/100', 'upperOpen': False}}
        cases = [{'c2': a, 'c3': b, 'symbolicSeconds': '1', 'status': 'CHECKED_CONDITIONAL',
                  'result': {'certifiedAssignments': [entry]}}
                 for a in specs if specs[a]['condition'] == 'C2'
                 for b in specs if specs[b]['condition'] == 'C3']
        result = optimization_grid.rank(cases, self.recipe, 0)
        self.assertEqual(result['status'], 'COMPLETE_BOUNDS_NOT_GLOBAL_OPTIMUM')
        self.assertEqual(result['fullBandCertifiedByLowerBound'][0]['distanceGridSteps'], '0')
        self.assertTrue(result['unresolvedCompetitorsRemain'])
        self.assertTrue(result['equalSupportGroups'])
        self.assertEqual(optimization_grid_reference.verify(cases, result, self.recipe, 0)['status'], 'PASS')
