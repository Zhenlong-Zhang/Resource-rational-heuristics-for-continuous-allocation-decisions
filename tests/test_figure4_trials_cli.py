"""Test conditional 30-cell wiring with synthetic, non-study trials."""
import importlib.util
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Figure4TrialCliTest(unittest.TestCase):
    def test_complete_and_mismatched_price(self):
        spec = importlib.util.spec_from_file_location('figure4_trial_cli', ROOT / 'scripts/reduce_figure4_trials.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        cells = []
        for condition in ('C1', 'C2', 'C3', 'C4', 'C5'):
            for price in cli.PRICES:
                schedules = []
                for variant in range(9):
                    rows = []
                    for replicate in range(1, 11):
                        for main in range(1, 11):
                            active = replicate == 1 and main in (1, 2)
                            rows.append({'condition': condition, 'price': price, 'epoch': 'synthetic',
                                'replicateId': replicate, 'variant': variant, 'main': main,
                                'latentDisplayed': [11 + main if active else 10, 10], 'initialBudget': 1000,
                                'higherNeedShare': [str(main - 1), '1'] if active else None,
                                'nonTie': active, 'status': 'complete' if active else 'exact_tie',
                                'reason': None if active else 'equal_true_needs'})
                    schedules.append({'variant': variant, 'block': 0, 'replicates': list(range(1, 11)), 'rows': rows})
                cells.append({'condition': condition, 'price': price, 'epoch': 'synthetic', 'schedules': schedules})
        data = {'schema': 'figure4-trial-rows-v1', 'cells': cells}
        result = cli.calculate(data)
        self.assertEqual(len(result['cells']), 30)
        self.assertEqual(result['cells'][0]['folds'][0]['nAfterTies'], 2)
        self.assertEqual(result['cells'][0]['summary']['sampleVariance'], ['0', '1'])
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / 'input.json', Path(directory) / 'output.json'
            raw = json.dumps(data).encode()
            source.write_bytes(raw)
            command = [sys.executable, str(ROOT / 'scripts/reduce_figure4_trials.py'), '--input', str(source),
                       '--sha256', hashlib.sha256(raw).hexdigest(), '--output', str(output)]
            subprocess.run(command, check=True, capture_output=True)
            observed = json.loads(output.read_text())
            self.assertEqual(len(observed['cells']), 30)
            self.assertEqual(observed['inputSHA256'], hashlib.sha256(raw).hexdigest())
            output.unlink()
            source.write_bytes(raw + b' ')
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
        cells[0]['schedules'][0]['rows'][0]['price'] = 'rho_0.01'
        with self.assertRaises(ValueError):
            cli.calculate(data)


if __name__ == '__main__':
    unittest.main()
