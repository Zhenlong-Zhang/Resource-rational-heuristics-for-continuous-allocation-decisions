"""Synthetic initial-route file binding and resume checks."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from src.design_validation.strategy_cards import adaptive_initial, adaptive_initial_reference, inputs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


class InitialCliTest(unittest.TestCase):
    def test_aggregate_keeps_unresolved(self):
        spec = importlib.util.spec_from_file_location('initial_aggregate_cli', ROOT / 'scripts/reproduce_adaptive_initial.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        roots = [{'id': [condition, variant, main]} for condition in ('C1', 'C2', 'C4')
                 for variant in range(9) for main in range(1, 11)]
        binding = {'runtime': 'synthetic-test-only'}
        def candidate(root):
            return {'id': root['id'], 'status': 'UNRESOLVED_ACTIVE_SEARCH',
                    'scope': 'fresh initial action asks; no no-question alias'}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(inputs, 'load', return_value=(binding, roots)), \
             patch.object(inputs, 'runtime', return_value=binding['runtime']), \
             patch.object(adaptive_initial, 'evaluate', side_effect=candidate), \
             patch.object(adaptive_initial_reference, 'verify',
                          return_value={'status': 'PASS_CONSERVATIVE_UNRESOLVED', 'rootStatus': 'UNRESOLVED_ACTIVE_SEARCH'}):
            for phase in ('produce', 'check', 'aggregate', 'aggregate'):
                with patch.object(sys, 'argv', ['runner', phase, '--inputs', directory, '--output', directory]):
                    result = cli.main()
                    if phase == 'aggregate':
                        self.assertEqual(result['status'], 'UNRESOLVED')
                        self.assertEqual(len(result['unresolved']), 270)

    def test_binding_and_resume(self):
        spec = importlib.util.spec_from_file_location('initial_cli', ROOT / 'scripts/reproduce_adaptive_initial.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        value = {'id': ['C1', 0, 1]}
        binding = {'runtime': 'synthetic-test-only'}
        candidate = {'id': value['id'], 'status': 'UNRESOLVED_ACTIVE_SEARCH',
                     'scope': 'fresh initial action asks; no no-question alias'}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(inputs, 'load', return_value=(binding, [value])), \
             patch.object(inputs, 'runtime', return_value=binding['runtime']), \
             patch.object(adaptive_initial, 'evaluate', return_value=candidate), \
             patch.object(adaptive_initial_reference, 'verify',
                          return_value={'status': 'PASS_CONSERVATIVE_UNRESOLVED', 'rootStatus': candidate['status']}):
            for phase in ('produce', 'check', 'produce', 'check'):
                with patch.object(sys, 'argv', ['runner', phase, '--inputs', directory, '--output', directory]):
                    self.assertEqual(cli.main()['roots'], 1)
            path = Path(directory) / 'C1_0_1.json'
            doc = json.loads(path.read_text())
            doc['historicalParity'] = True
            path.write_text(json.dumps(doc))
            with patch.object(sys, 'argv', ['runner', 'check', '--inputs', directory, '--output', directory]):
                with self.assertRaises(ValueError):
                    cli.main()
            with patch.object(sys, 'argv', ['runner', 'aggregate', '--inputs', directory, '--output', directory]):
                with self.assertRaises(ValueError):
                    cli.main()
