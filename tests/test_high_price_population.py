"""Verify strict 53-bit mass, root-mixing order and independent projection."""
import unittest
from unittest.mock import patch
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

from src.design_validation import high_price_population as p, high_price_population_reference as r


class HighPricePopulationTest(unittest.TestCase):
    def test_strict_grid_and_invalid_cdf(self):
        for cdf in (['0x1.0000000000000p-1']*100, ['0x0.0p+0']*100,
                    ['0x1.0000000000000p-54']*100):
            self.assertEqual(p.cdf_counts(cdf), r.strict_counts(cdf))
        self.assertEqual(p.cdf_counts(['0x1.0000000000000p-54']*100)[0], 1)
        with self.assertRaises(ValueError):
            p.cdf_counts(['0x1.0000000000000p-1', '0x0.0p+0'] + ['0x1.0000000000000p-1']*98)

    def test_display_ties_and_mixture_before_conditioning(self):
        a, b = [0]*100, [0]*100
        a[37], b[62] = p.GRID, p.GRID
        moment = p.root_moments(a, b, 52250, 'B', 750)
        self.assertEqual(moment, r.root_moments(a, b, 52250, 'B', 750))
        self.assertEqual(moment['b'], ['3', '4'])
        self.assertEqual(p.schedule([moment]*10)['reason'], 'zero_gap_variance')
        tie = p.root_moments(a, a, 52250, 'A', 500)
        self.assertEqual(p.schedule([tie]*10)['reason'], 'zero_non_tie_mass')
        root1 = dict(q=['1','1'], a=['1','1'], b=['0','1'], c=['1','1'], d=['0','1'])
        root2 = dict(q=['1','2'], a=['1','1'], b=['1','2'], c=['2','1'], d=['1','1'])
        rows = [root1]*5 + [root2]*5
        result = p.schedule(rows)
        self.assertEqual(result, r.schedule(rows))
        self.assertEqual(result['moments']['q'], ['3', '4'])
        self.assertEqual(result['slope'], ['1', '1'])

    def test_public_entry_with_synthetic_inputs(self):
        repo = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location('population_cli', repo/'scripts/reproduce_high_price_population.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        roots = [{'variant': v, 'main': m, 'budgetMillihours': 1000,
                  'firstLogical': 'A', 'firstDisplayIndex': 500,
                  'cdfA': ['0x1.0000000000000p+0']*100,
                  'cdfB': ['0x0.0p+0']*100}
                 for v in range(9) for m in range(1, 11)]
        fixture = [{'condition': c, 'roots': roots} for c in ('C2', 'C4')]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'result.json'
            with patch.object(cli.scientific, 'load', return_value=fixture), \
                    patch.object(sys, 'argv', ['population', '--policy-directory', tmp, '--output', str(output)]):
                cli.main()
            result = json.loads(output.read_bytes())
            self.assertEqual([x['status'] for x in result['conditions']], ['unavailable', 'unavailable'])
            self.assertTrue(all(x['meanSlope'] is None for x in result['conditions']))


if __name__ == '__main__':
    unittest.main()
