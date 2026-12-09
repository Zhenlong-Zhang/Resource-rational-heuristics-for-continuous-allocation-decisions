"""Synthetic CLI wiring and per-root resumption, not source authentication."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.design_validation.strategy_cards import inputs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from test_ask_each_g import root


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


class StrategyPartialCliTest(unittest.TestCase):
    def test_produce_check_and_resume(self):
        source = root()
        source['display']['singleReport'] = [['10.0']*100, ['10.0']*100]
        binding = {'runtime': 'synthetic-test-only'}
        lower = module('reproduce_ask_lower')
        each = module('reproduce_ask_each_g')
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(inputs, 'load', return_value=(binding, [source])), \
             patch.object(inputs, 'runtime', return_value=binding['runtime']):
            for runner in (lower, each):
                output = Path(directory) / runner.__name__
                for phase in ('produce', 'check', 'produce', 'check'):
                    argv = ['runner', phase, '--inputs', directory, '--output', str(output)]
                    with patch.object(sys, 'argv', argv):
                        self.assertEqual(runner.main()['roots'], 1)
                self.assertEqual(len(list(output.glob('*.json'))), 2)
