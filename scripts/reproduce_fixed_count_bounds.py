"""Compute conditional fixed-question upper bounds from a supplied task and ideal law."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True,
                        help='JSON with task and evaluator-only ideal-law fields')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from src.design_validation import fixed_count_bounds, fixed_count_bounds_reference
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards.inputs import write
    _require_ignored(args.output, ROOT)
    document = json.loads(args.input.read_text())
    bounds = fixed_count_bounds.produce(document['task'], document['law'])
    independent = fixed_count_bounds_reference.reconstruct(document['task'], document['law'])
    if bounds != independent:
        raise ValueError('Independent fixed-count bound mismatch')
    write(args.output, {'schema': 'conditional-fixed-count-bounds-v1', 'bounds': bounds,
                        'check': 'independent arithmetic agreed',
                        'scope': 'conditional on independently authenticated interval enclosure, independent latent needs, and conditionally iid reports with the supplied shared channel; not an actual score or historical identity'})
    print(json.dumps({'status': 'CHECKED_CONDITIONAL'}))


if __name__ == '__main__':
    main()
