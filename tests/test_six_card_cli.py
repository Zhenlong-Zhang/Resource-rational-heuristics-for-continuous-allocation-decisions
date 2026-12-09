"""Synthetic one-root six-card interface; no original policy samples."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.design_validation.strategy_cards import inputs
from src.design_validation.strategy_cards import six_card_root
from test_ask_each_g import root

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


class SixCardCliTest(unittest.TestCase):
    def test_unresolved_never_ranked(self):
        outcome = six_card_root._assemble(['C1', 0, 1], {}, {'status': 'UNRESOLVED'}, {}, {},
                                          {'byOrder': [{'unresolved': ['0', '1/10']},
                                                       {'unresolved': ['0', '0']}]}, {})
        self.assertEqual(outcome['status'], 'UNAVAILABLE_UNRESOLVED')
        self.assertIsNone(outcome['rows'])

    def test_produce_check_resume(self):
        value = root()
        value['id'] = ['C1', 0, 1]
        value['display']['root'] = ['10.0', '10.0']
        value['display']['singleReport'] = [['10.0']*100, ['10.0']*100]
        spec = importlib.util.spec_from_file_location('six_card_cli', ROOT / 'scripts/reproduce_six_card_menu.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        binding = {'runtime': 'synthetic-test-only'}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(inputs, 'load', return_value=(binding, [value])), \
             patch.object(inputs, 'runtime', return_value=binding['runtime']):
            for phase in ('produce', 'check', 'produce', 'check'):
                argv = ['runner', phase, '--inputs', directory, '--output', directory]
                with patch.object(sys, 'argv', argv):
                    self.assertEqual(cli.main()['roots'], 1)
            self.assertEqual(len(list(Path(directory).glob('*.json'))), 2)
            with patch.object(sys, 'argv', ['runner', 'aggregate', '--inputs', directory, '--output', directory]):
                with self.assertRaises(ValueError):
                    cli.main()
