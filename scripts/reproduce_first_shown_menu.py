"""Independently check and aggregate a complete first-shown six-card menu."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--six', type=Path, required=True)
    parser.add_argument('--first-shown', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/strategy_cards.json')
    parser.add_argument('--node', default='node')
    args = parser.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    from threadpoolctl import threadpool_limits
    from src.design_validation import (first_shown, first_shown_reference,
                                       first_shown_menu, first_shown_menu_reference)
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards import inputs, six_card_root
    from reproduce_ask_lower import publish

    _require_ignored(args.output, ROOT)
    with threadpool_limits(limits=1):
        binding, roots = inputs.load(args.inputs, args.config, node=args.node)
        expected = {(c, v, m) for c in ('C1', 'C2', 'C3', 'C4', 'C5')
                    for v in range(9) for m in range(1, 11)}
        if binding['runtime'] != inputs.runtime() or {tuple(r['id']) for r in roots} != expected or len(roots) != 450:
            raise ValueError('Complete compatible 450-root input required')
        algorithm = {'producerSHA256': inputs.file_sha(Path(first_shown.__file__)),
                     'readerSHA256': inputs.file_sha(Path(first_shown_reference.__file__))}
        rows, unresolved = [], []
        for root in roots:
            key = '_'.join(map(str, root['id']))
            six = json.loads((args.six / (key + '.json')).read_text())
            first = json.loads((args.first_shown / (key + '.json')).read_text())
            root_sha = inputs.digest(root)
            if (six.get('schema') != 'six-card-root-v1' or first.get('schema') != 'first-shown-run-v1' or
                    six.get('inputBinding') != binding or first.get('inputBinding') != binding or
                    six.get('rootSHA256') != root_sha or first.get('rootSHA256') != root_sha or
                    first.get('algorithm') != algorithm):
                raise ValueError('Source, algorithm or root binding differs: ' + key)
            # Receipts are not authority: recompute both independent checks.
            six_card_root.verify(root, six['row'])
            first_shown_reference.check(root, first['row'])
            if six['row']['status'] != 'CHECKED_CONDITIONAL_ROOT':
                unresolved.append(key)
                continue
            rows.extend(first_shown_menu.combine(root, six['row'], first['row']))
        if unresolved:
            return {'status': 'UNAVAILABLE_UNRESOLVED', 'roots': unresolved,
                    'scope': 'no completed six-card ranking'}
        result = first_shown_menu.evaluate(rows)
        result['additionalCheck'] = first_shown_menu_reference.verify(rows, result)
        result['inputBinding'] = binding
        args.output.parent.mkdir(parents=True, exist_ok=True)
        publish(args.output, result)
        return {'status': 'PASS', 'roots': len(roots), 'historicalParity': False}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
