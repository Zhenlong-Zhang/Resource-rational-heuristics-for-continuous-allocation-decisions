"""Small synthetic streamed pair and rejection checks."""
from fractions import Fraction as F
from pathlib import Path
import tempfile
import unittest
from src.design_validation import f3_sides, f3_stream, f3_stream_reference


class F3StreamTest(unittest.TestCase):
    def test_partial_reader_and_tamper(self):
        prior = {1: (1, 1), 2: (1, 1)}
        channel = {1: {1: (2, 2), 2: (0, 0)}, 2: {1: (0, 0), 2: (2, 2)}}
        render = lambda h: str(h[-1])
        two = f3_sides.side(prior, channel, (1, 2), 2, render, first=1, bits=1)
        one = f3_sides.side(prior, channel, (1, 2), 1, render, bits=1)
        ledger = {'pathStatus': 'complete-actor-path', 'knownSeconds': '1', 'oneSecondMemberSeconds': '2'}
        evaluate = lambda a, b: {'index': None if a == '2' else 500, 'ledger': ledger}
        check = lambda a, b, record: record if record == evaluate(a, b) else (_ for _ in ()).throw(ValueError())
        payoff = lambda slot, latent, index: (F(latent), F(latent))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pairs.jsonl'
            result = f3_stream.produce(two, one, 0, 1, evaluate, payoff, path)
            checked = f3_stream_reference.receive(two, one, 0, 1, path, result, check, payoff)
            self.assertEqual(checked['status'], 'PASS_PARTIAL')
            path.write_bytes(path.read_bytes() + b'{}\n')
            with self.assertRaises(ValueError):
                f3_stream_reference.receive(two, one, 0, 1, path, result, check, payoff)
