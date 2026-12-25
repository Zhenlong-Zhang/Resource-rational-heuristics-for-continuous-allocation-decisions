"""Evaluate a supplied finite joint reward/duration model under a deadline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    from src.design_validation import timed_session, timed_session_reference
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards.inputs import write
    _require_ignored(a.output, ROOT)
    raw = a.input.read_bytes()
    if hashlib.sha256(raw).hexdigest() != a.sha256:
        raise ValueError('Input content hash differs')
    doc = json.loads(raw)
    result = timed_session.solve(doc)
    checked = timed_session_reference.verify(doc, result)
    write(a.output, {'inputSHA256': a.sha256, 'result': result, 'check': checked,
                     'scope': 'conditional supplied finite menu; input provenance and human timing not authenticated'})
    print(json.dumps({'status': 'CONDITIONAL_CHECKED'}))


if __name__ == '__main__':
    main()
