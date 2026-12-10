"""Real Node displays and synthetic initial decisions, without random draws."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.design_validation.strategy_cards import inputs
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


class NativeInitialTest(unittest.TestCase):
    def test_native_display_and_initial_cli(self):
        node = os.environ.get('SYNTHETIC_NODE') or shutil.which('node')
        if not node:
            self.skipTest('Node 22.14.0 is required for native display integration')
        roots = []
        for condition, centres, budget in (('C1', (9, 9), 100000), ('C4', (9, 89), 10000)):
            logs = [[float(0 if i == centre else -1000).hex() for i in range(100)] for centre in centres]
            roots.append({'id': [condition, 0, 1], 'orderedPhysical': ['A', 'B'], 'logsHex': logs,
                          'logBits': [[struct.pack('>d', float.fromhex(x)).hex() for x in row] for row in logs],
                          'task': {'condition_id': condition, 'template_id': 'synthetic', 'scale': 1.,
                                   'gap_offset': 0., 'prior_centres': [float(centres[0]+1), float(centres[1]+1)],
                                   'prior_spreads': [1., 1.],
                                   'report_width': 1000., 'total_millihours': budget, 'cost_millihours': 100,
                                   'repeat_count_per_30': 1, 'allocation_denominator': 1000,
                                   'max_assessments': 20, 'alpha': .5, 'loss_multiplier': 2.,
                                   'gpa_baseline': 3.5, 'gpa_scale': .03}})
        roots = inputs.render(roots, node)
        self.assertEqual([r['display']['root'] for r in roots], [['10.0', '10.0'], ['10.0', '90.0']])
        spec = importlib.util.spec_from_file_location('initial_native_cli', ROOT / 'scripts/reproduce_adaptive_initial.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with threadpool_limits(limits=1):
            binding = {'runtime': inputs.runtime()}
            with tempfile.TemporaryDirectory() as directory, patch.object(inputs, 'load', return_value=(binding, roots)):
                for phase in ('produce', 'check'):
                    with patch.object(sys, 'argv', ['runner', phase, '--inputs', directory,
                                                     '--output', directory, '--node', node]):
                        self.assertEqual(cli.main()['roots'], 2)
                for condition, alias in (('C1', 'G'), ('C4', 'L')):
                    value = json.loads((Path(directory) / (condition + '_0_1.json')).read_text())['row']
                    check = json.loads((Path(directory) / (condition + '_0_1.check.json')).read_text())
                    self.assertEqual(value['alias'], alias)
                    self.assertEqual(check['independent']['status'], 'PASS_INDEPENDENT_CURRENT_ROOT_ALIAS')
