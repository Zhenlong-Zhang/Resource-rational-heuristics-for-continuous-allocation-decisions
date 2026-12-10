"""Conditionally reduce supplied, content-bound seven-member scientific evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.design_validation import seven_member_saved, seven_member_saved_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Externally supplied scientific evidence JSON')
    parser.add_argument('--sha256', required=True, help='Expected input-file SHA-256')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.sha256:
        raise ValueError('Supplied input does not match its expected content hash')
    value = json.loads(raw)
    result = seven_member_saved.calculate(value)
    seven_member_saved_reference.verify(value, result)
    envelope = {'schema': 'seven-member-conditional-output-v1', 'inputSHA256': args.sha256,
                'result': result, 'scope': 'conditional reduction; supplied source evidence is not authenticated'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(envelope, stream, sort_keys=True, indent=2)
        stream.write('\n')
    print(json.dumps({'status': 'PASS_CONDITIONAL', 'inputSHA256': args.sha256}))


if __name__ == '__main__':
    main()
