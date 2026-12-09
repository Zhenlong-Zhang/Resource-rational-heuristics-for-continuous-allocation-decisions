"""Real Node display plus synthetic-root CLI wiring, with no policy draws."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.design_validation.strategy_cards import inputs
from test_ask_each_g import root
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


class NativeSixCliTest(unittest.TestCase):
    def test_native_display_then_six_card(self):
        node = os.environ.get('SYNTHETIC_NODE') or shutil.which('node')
        if not node:
            self.skipTest('Node 22.14.0 is required for native display integration')
        value = root()
        value['id'] = ['C1', 0, 1]
        value['task']['report_width'] = 1000.0
        value['logsHex'] = [[float(0 if i == 9 else -1000).hex() for i in range(100)] for _ in range(2)]
        value['logBits'] = [[struct.pack('>d', float.fromhex(x)).hex() for x in row]
                            for row in value['logsHex']]
        value.pop('display')
        try:
            value = inputs.render([value], node)[0]
        except subprocess.CalledProcessError as error:
            self.fail('Synthetic Node rendering failed: ' + (error.stderr or 'no stderr'))
        self.assertEqual(value['display']['root'], ['10.0', '10.0'])
        spec = importlib.util.spec_from_file_location('six_native_cli', ROOT / 'scripts/reproduce_six_card_menu.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with threadpool_limits(limits=1):
            binding = {'runtime': inputs.runtime()}
            with tempfile.TemporaryDirectory() as directory, \
                 patch.object(inputs, 'load', return_value=(binding, [value])):
                for phase in ('produce', 'check'):
                    argv = ['runner', phase, '--inputs', directory, '--output', directory, '--node', node]
                    with patch.object(sys, 'argv', argv):
                        self.assertEqual(cli.main()['roots'], 1)
                record = json.loads((Path(directory) / 'C1_0_1.json').read_text())
                receipt = json.loads((Path(directory) / 'C1_0_1.check.json').read_text())
                self.assertEqual(record['row']['status'], 'CHECKED_CONDITIONAL_ROOT')
                self.assertEqual({row['card'] for row in record['row']['rows']}, {'E', 'G', 'H', 'L', 'N', 'Q'})
                self.assertEqual(receipt['evidence']['status'], 'PASS_CONDITIONAL_ROOT')
