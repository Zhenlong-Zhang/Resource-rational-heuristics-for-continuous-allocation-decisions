"""Synthetic conditional arithmetic; no historical data or policy draws."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import unittest

from src.design_validation.seven_member_saved import calculate
from src.design_validation.seven_member_saved_reference import verify


def example():
    cards = ('E', 'G', 'H', 'L', 'Q', 'N')
    roots = [[v, m] for v in range(9) for m in range(1, 11)]
    rho = str(Fraction.from_float(.001))
    conditions = {}
    for cond in ('C1', 'C2', 'C3', 'C4', 'C5'):
        best = 'N' if cond == 'C5' else 'E'
        rank = {card: (1 if card == best else 0) for card in cards}
        pairs = [{'first': a, 'second': b,
                  'gapInterval': [str(rank[a] - rank[b])] * 2,
                  'timeInterval': ['0', '0']}
                 for a in cards for b in cards if a != b]
        aliases = {'C1': 'G', 'C2': 'G', 'C4': 'L'}
        alias = None
        bound = None
        if cond in aliases:
            alias = {'card': aliases[cond], 'sameRootBudgetLaw': True,
                     'timeSeconds': '273/20', 'tariffSeconds': '273/20',
                     'rootTargets': [{'root': list(root), 'adaptiveTarget': 500,
                                      'aliasTarget': 500, 'questions': [0, 0]}
                                     for root in roots]}
        else:
            bound = {'comparator': best, 'lower': '1/10', 'rho': rho,
                     'scope': ('continuous_u_c3_e_minus_a_partial_event' if cond == 'C3'
                               else 'continuous_u_c5_n_minus_a_partial_event')}
        conditions[cond] = {'roots': deepcopy(roots),
                            'rootDigests': [{'root': list(root), 'sha256': '0' * 64} for root in roots], 'pairs': pairs,
                            'alias': alias, 'adaptiveBound': bound}
    return {'schema': 'seven-member-conditional-input-v1', 'rho': rho,
            'units': {'gap': 'gpa', 'time': 'seconds', 'rho': 'gpa_per_second',
                      'grant': 'one_second_member'},
            'identity': {'sixCardLaw': 'accepted_saved_450', 'c4Bridge': 'same_law_not_bytewise',
                         'c3Bound': 'accepted_139_continuous_u', 'c5Bound': 'accepted_141_continuous_u'},
            'conditions': conditions}


class SevenMemberSavedTest(unittest.TestCase):
    def test_strict_and_independent_reader(self):
        data = example()
        result = calculate(data)
        self.assertTrue(verify(data, result))
        self.assertEqual(result['conditions']['C1']['winner'], 'E')
        self.assertEqual(result['conditions']['C3']['winner'], 'E')
        self.assertEqual(result['conditions']['C5']['winner'], 'N')
        self.assertIsNone(result['conditions']['C3']['adaptiveComparisons']['G'])

    def test_unresolved_nonpositive_bound(self):
        for lower in ('0', '-1'):
            data = example()
            data['conditions']['C3']['adaptiveBound']['lower'] = lower
            result = calculate(data)
            self.assertIsNone(result['conditions']['C3']['winner'])
            self.assertTrue(verify(data, result))

    def test_alias_time_offset_and_zero_strictness(self):
        data = example()
        data['conditions']['C1']['alias']['timeSeconds'] = '100'
        result = calculate(data)
        expected = Fraction.from_float(.001) * (Fraction(100) - Fraction(273, 20))
        self.assertEqual(result['conditions']['C1']['adaptiveComparisons']['G']['aMinusOtherInterval'],
                         [str(expected), str(expected)])
        self.assertTrue(verify(data, result))
        pairs = data['conditions']['C1']['pairs']
        for pair in pairs:
            if (pair['first'], pair['second']) == ('G', 'H'):
                pair['timeInterval'] = ['2', '3']
            elif (pair['first'], pair['second']) == ('H', 'G'):
                pair['timeInterval'] = ['-3', '-2']
        result = calculate(data)
        rho = Fraction.from_float(.001)
        self.assertEqual(result['conditions']['C1']['adaptiveComparisons']['H']['aMinusOtherInterval'],
                         [str(-rho * (Fraction(3) + Fraction(273, 20) - 100)),
                          str(-rho * (Fraction(2) + Fraction(273, 20) - 100))])
        self.assertTrue(verify(data, result))
        data['conditions']['C1']['pairs'][0]['gapInterval'] = ['0', '0']
        with self.assertRaises(ValueError):
            calculate(data)

    def test_invalid_claims_are_rejected(self):
        for change in ('root', 'root_digest', 'target', 'duplicate', 'unit', 'price', 'scope', 'version', 'interval'):
            data = example()
            c = data['conditions']['C1']
            if change == 'root':
                c['roots'][0] = c['roots'][1][:]
            elif change == 'root_digest':
                c['rootDigests'][0]['sha256'] = 'bad'
            elif change == 'target':
                c['alias']['rootTargets'][0]['aliasTarget'] = 499
            elif change == 'duplicate':
                c['pairs'][-1] = deepcopy(c['pairs'][0])
            elif change == 'unit':
                data['units']['time'] = 'minutes'
            elif change == 'price':
                data['rho'] = '1/1000'
            elif change == 'scope':
                data['conditions']['C3']['adaptiveBound']['scope'] = 'other'
            elif change == 'version':
                data['identity']['c3Bound'] = 'later_bound'
            else:
                c['pairs'][0]['gapInterval'] = ['1', '-1']
            with self.assertRaises(ValueError):
                calculate(data)
            with self.assertRaises(ValueError):
                verify(data, {})

    def test_reader_rejects_mutated_output(self):
        data = example()
        result = calculate(data)
        result['conditions']['C3']['winner'] = 'A'
        with self.assertRaises(ValueError):
            verify(data, result)

    def test_cli_binds_input_hash_and_refuses_overwrite(self):
        runner = Path(__file__).resolve().parents[1] / 'scripts' / 'reduce_seven_member_evidence.py'
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'input.json'
            output = Path(directory) / 'output.json'
            raw = json.dumps(example()).encode()
            source.write_bytes(raw)
            command = [sys.executable, str(runner), '--input', str(source), '--sha256',
                       hashlib.sha256(raw).hexdigest(), '--output', str(output)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(output.read_text())['result']['conditions']['C3']['winner'], 'E')
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            output.unlink()
            source.write_bytes(raw + b' ')
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
