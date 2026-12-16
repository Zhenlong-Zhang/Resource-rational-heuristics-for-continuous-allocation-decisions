"""Evaluate and independently check the first-displayed ask-once rule."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('produce', 'check'))
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/strategy_cards.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', help='Comma-separated prepared roots, e.g. C3:0:1')
    parser.add_argument('--node', default='node')
    args = parser.parse_args()
    for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[variable] = '1'
    from threadpoolctl import threadpool_limits
    from reproduce_ask_lower import publish
    from src.design_validation.strategy_cards import inputs
    from src.design_validation import first_shown, first_shown_reference
    from src.design_validation.c5_public_reproduction import _require_ignored
    _require_ignored(args.output, ROOT)
    algorithm = {
        'producerSHA256': inputs.file_sha(Path(first_shown.__file__)),
        'readerSHA256': inputs.file_sha(Path(first_shown_reference.__file__)),
    }
    with threadpool_limits(limits=1):
        binding, roots = inputs.load(args.inputs, args.config, node=args.node)
        if binding['runtime'] != inputs.runtime():
            raise ValueError('Execution runtime differs from prepared inputs')
        indexed = {':'.join(map(str, root['id'])): root for root in roots}
        if len(indexed) != len(roots):
            raise ValueError('Duplicate prepared root')
        selected = list(indexed) if not args.only else args.only.split(',')
        if len(set(selected)) != len(selected) or any(key not in indexed for key in selected):
            raise ValueError('Selection must contain distinct prepared roots')
        args.output.mkdir(parents=True, exist_ok=True)
        for key in selected:
            root = indexed[key]
            path = args.output / (key.replace(':', '_') + '.json')
            check = args.output / (key.replace(':', '_') + '.check.json')
            if args.phase == 'produce' and not path.exists():
                publish(path, {'schema': 'first-shown-run-v1', 'inputBinding': binding,
                               'algorithm': algorithm,
                               'rootSHA256': inputs.digest(root), 'row': first_shown.evaluate(root)})
            doc = json.loads(path.read_text(encoding='utf-8'))
            if (doc.get('schema') != 'first-shown-run-v1' or doc.get('inputBinding') != binding or
                    doc.get('algorithm') != algorithm or
                    doc.get('rootSHA256') != inputs.digest(root)):
                raise ValueError('Output does not match prepared inputs')
            if args.phase == 'check':
                evidence = first_shown_reference.check(root, doc['row'])
                expected = {'schema': 'first-shown-check-v1', 'outputSHA256': inputs.digest(doc), 'evidence': evidence}
                if check.exists():
                    if json.loads(check.read_text(encoding='utf-8')) != expected:
                        raise ValueError('Existing check differs')
                else:
                    publish(check, expected)
        return {'phase': args.phase, 'roots': len(selected), 'scope': 'first displayed; fresh ideal-law result'}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
