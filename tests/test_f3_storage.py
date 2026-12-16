"""Synthetic atomic commit and missing-reader-only recovery checks."""
from pathlib import Path
import tempfile
import unittest
from src.design_validation import f3_storage


class F3StorageTest(unittest.TestCase):
    def test_interrupted_reader_recovers_producer_once_and_rechecks(self):
        intent = {'bindingSHA256': 'test', 'order': 0, 'firstReport': 5}
        calls = []
        def produce(path):
            calls.append('produce')
            path.write_bytes(b'example')
            return {'value': 3}
        def interrupted(producer, evidence):
            raise RuntimeError('simulated reader interruption')
        def check(producer, evidence):
            if producer != {'value': 3} or evidence.read_bytes() != b'example':
                raise ValueError('bad evidence')
            return {'status': 'PASS'}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with self.assertRaises(RuntimeError):
                f3_storage.run(output, 's', intent, produce, interrupted, lambda x: x)
            self.assertFalse((output / 's').exists())
            self.assertEqual(f3_storage.run(output, 's', intent, produce, check, lambda x: x), 'recovered')
            self.assertEqual(calls, ['produce'])
            self.assertEqual(f3_storage.run(output, 's', intent, produce, check, lambda x: x), 'rechecked')
            (output / 's' / 'evidence.jsonl').write_bytes(b'tampered')
            with self.assertRaises(ValueError):
                f3_storage.run(output, 's', intent, produce, check, lambda x: x)

    def test_changed_binding_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            intent = {'bindingSHA256': 'a', 'order': 0, 'firstReport': 1}
            def produce(path):
                path.write_bytes(b'e')
                return {'value': 1}
            check = lambda value, path: {'status': 'PASS'}
            f3_storage.run(output, 's', intent, produce, check, lambda x: x)
            with self.assertRaises(ValueError):
                f3_storage.run(output, 's', dict(intent, bindingSHA256='b'), produce, check, lambda x: x)
