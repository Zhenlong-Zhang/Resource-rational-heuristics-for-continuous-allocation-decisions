"""Check hash-bound saved-fit CLI without sampling or fitting."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class VarianceCliTest(unittest.TestCase):
    def test_cli_and_bad_hash(self):
        fits = [{'replicateId': r, 'displayReplicateIndex': r-1, 'variant': v, 'status': 'defined',
                 'reason': None, 'eligibleMains': list(range(1, 11)), 'tieMains': [],
                 'slope': [str(int(r == 3 and v == 0)), '1']}
                for r in (2, 3) for v in range(9)]
        with tempfile.TemporaryDirectory() as directory:
            source, target = Path(directory) / 'fits.json', Path(directory) / 'variance.json'
            raw = json.dumps({'fits': fits, 'identity': 'synthetic'}).encode()
            source.write_bytes(raw)
            command = [sys.executable, str(ROOT / 'scripts/reproduce_high_price_variance.py'),
                       '--fits', str(source), '--fits-sha256', hashlib.sha256(raw).hexdigest(),
                       '--replicates', '2:3', '--output', str(target)]
            subprocess.run(command, check=True, capture_output=True)
            value = json.loads(target.read_text())
            self.assertEqual(value['result']['components']['meanS2']['estimate'], ['1', '18'])
            self.assertEqual(value['inputIdentityClaim'], 'synthetic')
            self.assertFalse(value['inputIdentityAuthenticated'])
            target.unlink()
            source.write_bytes(raw + b' ')
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)


if __name__ == '__main__':
    unittest.main()
