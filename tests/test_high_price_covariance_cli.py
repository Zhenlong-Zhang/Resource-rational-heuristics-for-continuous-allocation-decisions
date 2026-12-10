"""Check source-to-diagnostic wiring and refusal of invalid fixed actions."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.design_validation import high_price_population as population
from src.design_validation import high_price_population_reference as reference

ROOT = Path(__file__).resolve().parents[1]


class CovarianceCliTest(unittest.TestCase):
    def test_real_main_with_synthetic_loader_and_exact_law(self):
        spec = importlib.util.spec_from_file_location('covariance_cli_real', ROOT / 'scripts/reproduce_high_price_covariance.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        zero, one = float(0).hex(), float(1).hex()
        roots = []
        for v in range(9):
            for m in range(1, 11):
                b = 2 if m % 2 else 3
                roots.append({'variant': v, 'main': m, 'firstDisplayIndex': 0 if m % 2 else 1000,
                              'cdfA': [one] * 100, 'cdfB': [zero] * (b - 1) + [one] * (101 - b),
                              'budgetMillihours': 1000, 'firstLogical': 'A'})
        conditions = [{'condition': 'C4', 'roots': roots}]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'summary.json'
            argv = ['runner', '--policy-directory', directory, '--output', str(output)]
            with patch.object(cli.scientific, 'load', return_value=conditions), patch.object(sys, 'argv', argv):
                cli.main()
            result = json.loads(output.read_text())['result']['mean_fields']
            self.assertEqual(result['slope'], ['-1', '1'])
            self.assertEqual(result['gapGivenY1'], ['1', '1'])
            self.assertEqual(result['gapGivenY0'], ['2', '1'])
            for root in roots:
                root['firstDisplayIndex'] = 0
            output = Path(directory) / 'no-y0.json'
            argv[-1] = str(output)
            with patch.object(cli.scientific, 'load', return_value=conditions), patch.object(sys, 'argv', argv):
                cli.main()
            self.assertIsNone(json.loads(output.read_text())['result']['mean_fields']['gapGivenY0'])

    def test_calculate_uses_nine_complete_schedules(self):
        spec = importlib.util.spec_from_file_location('covariance_cli', ROOT / 'scripts/reproduce_high_price_covariance.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        roots = [{'variant': v, 'main': m, 'firstDisplayIndex': 0, 'cdfA': [], 'cdfB': [],
                  'budgetMillihours': 100, 'firstLogical': 'A'}
                 for v in range(9) for m in range(1, 11)]
        moments = [{'q': ['1', '1'], 'a': [str(x), '1'], 'b': [str(y), '1'],
                    'c': [str(x*x), '1'], 'd': [str(x*y), '1']}
                   for x, y in [(1, 0), (2, 1)] * 45]
        with patch.object(population, 'cdf_counts', return_value=[]), \
             patch.object(reference, 'strict_counts', return_value=[]), \
             patch.object(population, 'root_moments', side_effect=moments), \
             patch.object(reference, 'root_moments', side_effect=moments):
            value = cli.calculate([{'condition': 'C4', 'roots': roots}])
        self.assertEqual(value['result']['mean_fields']['slope'], ['1', '1'])
        roots[0]['firstDisplayIndex'] = 500
        with self.assertRaises(ValueError):
            cli.calculate([{'condition': 'C4', 'roots': roots}])


if __name__ == '__main__':
    unittest.main()
