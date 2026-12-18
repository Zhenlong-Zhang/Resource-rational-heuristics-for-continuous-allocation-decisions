"""Factorize a complete caller-authenticated five-condition label census."""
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
    from src.design_validation import factor_census, factor_census_reference
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards.inputs import write
    _require_ignored(a.output, ROOT)
    raw = a.input.read_bytes()
    if hashlib.sha256(raw).hexdigest() != a.sha256:
        raise ValueError('Supplied input hash mismatch')
    d = json.loads(raw)
    args = (d['fixed'], d['c2'], d['c3'], d['expectedC2'], d['expectedC3'])
    result = factor_census.census(*args)
    factor_census_reference.validate(result, *args)
    result['sourceScope'] = 'conditional on caller-authenticated label evidence; source authenticity not verified'
    write(a.output, result)
    print(json.dumps({'status': 'CONDITIONAL_CHECKED', 'pairs': result['pairs']}))


if __name__ == '__main__':
    main()
