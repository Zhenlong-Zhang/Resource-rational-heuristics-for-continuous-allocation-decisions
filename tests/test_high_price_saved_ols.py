"""Verify high-price exact OLS and independently checked CDF semantics."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.design_validation import c5_public_inputs
from src.design_validation import high_price_saved_ols as producer
from src.design_validation import high_price_saved_ols_reference as reader


class HighPriceSavedOlsTest(unittest.TestCase):
    def test_exact_fits_ties_rank_and_display_order(self):
        cases = [[(1, 1, 1000)] * 10, [(1, 2, 1000)] * 10,
                 [(i + 2, 1, 1000) if i % 2 else (1, i + 2, 1000) for i in range(10)]]
        for points in cases:
            self.assertEqual(producer.fit(2, 0, points), reader.fit(2, 0, points))
        self.assertEqual(producer.fit(2, 0, cases[0])['reason'], 'fewer_than_two_non_ties')
        self.assertEqual(producer.fit(2, 0, cases[1])['reason'], 'constant_non_tie_gap')
        self.assertEqual(producer.fit(2, 0, cases[2])['status'], 'defined')
        with self.assertRaises(ValueError):
            producer.fit(2, 0, cases[2][:-1])

    def test_summary_reader_and_tampering(self):
        points = [(i + 2, 1, 1000) if i % 2 else (1, i + 2, 1000) for i in range(10)]
        fits = [producer.fit(2, v, points) for v in range(9)]
        result = producer.summarize(fits, [2])
        reader.check_summary(fits, result, [2])
        self.assertEqual(result['cdfM']['denominator'], 1)
        damaged = copy.deepcopy(result)
        damaged['repetitions'][0]['S2'] = ['1', '1']
        with self.assertRaises(ValueError):
            reader.check_summary(fits, damaged, [2])
        repo = Path(__file__).resolve().parents[1]
        roots = c5_public_inputs.load_fixed_inputs(repo / 'configs/c5_fixed_initial_policy.json',
            '68b2fd36ef99aefcadb78e1831a9167134b62731787e4588d149668699c6d1a0')['roots']
        rows = []
        for root in roots:
            _, variant, main = root['rootKey']
            logical = {'A': main + 5, 'B': 1}
            displayed = [logical[k] for k in root['logicalToDisplayed']]
            budget = root['config']['task']['total_millihours']
            rows.append({'rootKey': root['rootKey'], 'replicateId': 2,
                         'ordinal': 90 + 10*variant + main-1,
                         'endpoint': {'rootKey': root['rootKey'], 'latentLogical': logical,
                                      'latentDisplayed': displayed, 'initialBudget': budget,
                                      'remainingBudget': budget, 'queryCount': 0,
                                      'nonTie': True, 'status': 'complete', 'reason': None,
                                      'higherNeedShare': ['1', '2']}})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fixture.json'
            path.write_text(json.dumps(rows))
            output = Path(tmp) / 'summary.json'
            subprocess.run([sys.executable, str(repo / 'scripts/reproduce_high_price_ols.py'),
                            '--replicates', '2:2', '--endpoints', str(path),
                            '--endpoints-sha256', hashlib.sha256(path.read_bytes()).hexdigest(),
                            '--output', str(output)], check=True)
            actual = json.loads(output.read_bytes())
            self.assertEqual(len(actual['fits']), 9)
            self.assertFalse(actual['historicalEquivalence'])
            self.assertEqual(actual['cdfM']['denominator'], 1)
            spec = importlib.util.spec_from_file_location('high_ols_cli', repo / 'scripts/reproduce_high_price_ols.py')
            cli = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cli)
            fake_output = Path(tmp) / 'fixed-seed-fixture.json'
            def fixture_draw(key, _latent):
                return {'category': key['mainIndex'] + (5 if key['logicalRecipient'] == 'A' else 20)}
            with patch.object(sys, 'argv', ['reproduce_high_price_ols.py', '--replicates', '2:2', '--output', str(fake_output)]), \
                    patch.object(cli.c5_public_streams, 'private_draw', side_effect=fixture_draw):
                cli.main()
            generated = json.loads(fake_output.read_bytes())
            self.assertEqual(len(generated['fits']), 9)
            self.assertFalse(generated['historicalEquivalence'])


if __name__ == '__main__':
    unittest.main()
