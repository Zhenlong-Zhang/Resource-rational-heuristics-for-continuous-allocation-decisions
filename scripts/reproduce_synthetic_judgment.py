"""Evaluate one deterministic synthetic judgment scenario, not human observations."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', type=int, choices=range(6), required=True)
    parser.add_argument('--size-index', type=int, choices=range(3), required=True)
    parser.add_argument('--replicate', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.replicate < 0:
        raise ValueError('Nonnegative synthetic replicate required')
    from src.design_validation import synthetic_judgment as p, synthetic_judgment_reference as r
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards.inputs import write
    _require_ignored(args.output, ROOT)
    tables, skips = r.replay(args.scenario, args.size_index, args.replicate)
    data = r.extract(r.SIZES[args.size_index], tables, skips)
    doc = {'origin':'fixed_synthetic_only', **{key: {c:data[c][key] for c in r.CONDS}
                                               for key in ('counts','paired','flow')}}
    result = p.evaluate(doc)
    if result != r.evaluate(data):
        raise ValueError('Independent inference differs')
    write(args.output, {'scenario': r.SCENARIOS[args.scenario][0], 'size': r.SIZES[args.size_index],
                        'replicate': args.replicate, 'result': result,
                        'scope': 'synthetic simulation, not human data or empirical power'})
    print(json.dumps({'status':'SYNTHETIC_CHECKED'}))


if __name__ == '__main__':
    main()
