"""Fresh folded-gap software tests use synthetic points, not study draws."""
import subprocess
import sys
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.design_validation import fresh_folded_gap

ROOT = Path(__file__).resolve().parents[1]


def synthetic_points(roots, latent, replicate, variant, run_id, seed):
    return [(10 + main, 10, 1000 + variant) for main in range(1, 11)]


def synthetic_roots():
    return [{'rootKey': ['C5', v, m], 'rootSHA256': '0' * 64,
             'logicalToDisplayed': ['A', 'B'] if m % 2 else ['B', 'A'],
             'config': {'task': {'total_millihours': 1000}}}
            for v in range(9) for m in range(1, 11)]


class FreshFoldedGapTest(unittest.TestCase):
    def test_synthetic_complete_fragment(self):
        result = fresh_folded_gap.generate_first_display(synthetic_roots(), None, 2, 'software-test', 17, point_source=synthetic_points)
        self.assertFalse(result['historicalEquivalence'])
        self.assertEqual((result['condition'], result['price']), ('C5', 'rho_0.01'))
        self.assertEqual(len(result['schedules']), 9)
        self.assertEqual(result['schedules'][0]['replicates'], list(range(2, 12)))
        self.assertTrue(all(len(x['rows']) == 100 for x in result['schedules']))
        self.assertTrue(result['summary']['defined'])

    def test_bad_roster_and_bounds_rejected(self):
        with self.assertRaises(ValueError):
            fresh_folded_gap.generate_first_display(synthetic_roots(), None, 1832, 'software-test', 17, point_source=synthetic_points)
        with self.assertRaises(ValueError):
            fresh_folded_gap.generate_first_display(synthetic_roots(), None, 2, 'software-test', 17, point_source=lambda *args: [])

    def test_ties_are_excluded(self):
        def points(roots, latent, replicate, variant, run_id, seed):
            return [(10, 10, 1000) if main == 1 else (10 + main, 10, 1000)
                    for main in range(1, 11)]
        result = fresh_folded_gap.generate_first_display(synthetic_roots(), None, 2, 'software-test', 17, point_source=points)
        self.assertEqual(result['folds'][0]['nAfterTies'], 90)
        self.assertEqual(len(result['folds'][0]['tieIDs']), 10)

    def test_test_domain_draw_and_display_mapping(self):
        grid = fresh_folded_gap.c5_public_streams.GRID
        a, b = (grid,) + (0,) * 99, (0, grid) + (0,) * 98
        latent = SimpleNamespace(roots=tuple(((a, ()), (b, ())) for _ in range(90)))
        result = fresh_folded_gap.generate_first_display(synthetic_roots(), latent, 2, 'software-test', 17)
        rows = result['schedules'][0]['rows']
        self.assertEqual(rows[0]['latentDisplayed'], [1, 2])
        self.assertEqual(rows[1]['latentDisplayed'], [2, 1])
        self.assertTrue(result['randomization']['group'].endswith('/software-test'))
        self.assertFalse(result['summary']['defined'])

    def test_fixed_equal_uses_test_domain_and_half_split(self):
        a = [math.log(1 - 99e-12)] + [math.log(1e-12)] * 99
        b = [math.log(1e-12), math.log(1 - 99e-12)] + [math.log(1e-12)] * 98
        roots = [{'conditionId': 'C1', 'scheduleVariant': v, 'mainIndex': m,
                  'logicalToDisplayed': ['A', 'B'] if m % 2 else ['B', 'A'],
                  'definition': {'budgetMillihours': 1000},
                  'initialLogs': [a, b] if m % 2 else [b, a]}
                 for v in range(9) for m in range(1, 11)]
        result = fresh_folded_gap.generate_fixed_equal(roots, 'C1', 1, 'software-test', 17)
        self.assertIn('/software-test', result['randomization']['group'])
        self.assertEqual(len(result['schedules']), 9)
        self.assertEqual(result['schedules'][0]['rows'][0]['latentDisplayed'], [1, 2])
        self.assertEqual(result['schedules'][0]['rows'][1]['latentDisplayed'], [2, 1])
        self.assertTrue(all(row['higherNeedShare'] == ['1', '2'] for row in result['schedules'][0]['rows'] if row['nonTie']))
        other = fresh_folded_gap.generate_fixed_equal(roots, 'C1', 1, 'software-test', 17,
                                                      price='rho_0', actions=[500] * 90)
        self.assertEqual(other['price'], 'rho_0')
        self.assertEqual(other['schedules'][0]['rows'][0]['latentDisplayed'],
                         result['schedules'][0]['rows'][0]['latentDisplayed'])

    def test_initial_stop_requires_agreement_and_rejects_search(self):
        root = {'definition': {'budgetMillihours': 1000}, 'initialLogs': [[0.0], [0.0]]}
        stop = {'action': 'fixed', 'stop': {'action': 'fixed', 'index': 750}}
        with patch.object(fresh_folded_gap.personal_time_sensitivity, 'rate_config', return_value={'task': {}}), \
                patch.object(fresh_folded_gap.personal_time_sensitivity, 'runtime_identity', return_value={'test': True}), \
                patch.object(fresh_folded_gap, 'TaskConfig', return_value=object()), \
                patch.object(fresh_folded_gap.budget_horizon, 'BudgetTask', return_value=object()), \
                patch.object(fresh_folded_gap.personal_time_sensitivity_streams, 'decision', return_value=stop), \
                patch.object(fresh_folded_gap.personal_time_sensitivity_reference, 'decision', return_value=stop):
            self.assertEqual(fresh_folded_gap.derive_noask_actions(None, [root])['records'][0]['index'], 750)
        ask = {'action': 'ask_A', 'stop': {'action': 'fixed', 'index': 750}}
        with patch.object(fresh_folded_gap.personal_time_sensitivity, 'rate_config', return_value={'task': {}}), \
                patch.object(fresh_folded_gap.personal_time_sensitivity, 'runtime_identity', return_value={'test': True}), \
                patch.object(fresh_folded_gap, 'TaskConfig', return_value=object()), \
                patch.object(fresh_folded_gap.budget_horizon, 'BudgetTask', return_value=object()), \
                patch.object(fresh_folded_gap.personal_time_sensitivity_streams, 'decision', return_value=ask), \
                patch.object(fresh_folded_gap.personal_time_sensitivity_reference, 'decision', return_value=ask):
            with self.assertRaises(ValueError):
                fresh_folded_gap.derive_noask_actions(None, [root])

    def test_unsupported_cell_fails_before_sampling(self):
        cmd = [sys.executable, str(ROOT / 'scripts/reproduce_fresh_folded_gap.py'),
               '--condition', 'C3', '--price', 'rho_0', '--run-id', 'software-test', '--seed', '17',
               '--output', '/tmp/unused-fold.json']
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('This fresh condition-price member is not implemented', result.stderr)


if __name__ == '__main__':
    unittest.main()
