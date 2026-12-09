"""Calculate source-bound partial Q contributions and independent readback.

Prepare original inputs with reproduce_strategy_cards.py. This workflow leaves
unresolved mass explicit; it is not a complete Q value or historical replay.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('produce', 'check'))
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/strategy_cards.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', help='Comma-separated prepared roots, e.g. C3:0:1')
    parser.add_argument('--node', default='node')
    args = parser.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    sys.path.insert(0, str(ROOT))
    from threadpoolctl import threadpool_limits
    from reproduce_ask_lower import publish
    from src.design_validation.strategy_cards import inputs, ask_each_g, ask_each_g_reference

    with threadpool_limits(limits=1):
        binding, roots = inputs.load(args.inputs, args.config, node=args.node)
        if binding['runtime'] != inputs.runtime():
            raise ValueError('Execution runtime differs from prepared inputs')
        indexed = {':'.join(map(str, root['id'])): root for root in roots}
        if len(indexed) != len(roots):
            raise ValueError('Duplicate prepared root')
        wanted = list(indexed) if not args.only else args.only.split(',')
        if len(set(wanted)) != len(wanted) or any(key not in indexed for key in wanted):
            raise ValueError('Selection must contain distinct prepared roots')
        args.output.mkdir(parents=True, exist_ok=True)
        for key in wanted:
            root = indexed[key]
            name = key.replace(':', '_')
            produced = args.output / (name + '.json')
            checked = args.output / (name + '.check.json')
            if args.phase == 'produce':
                if produced.exists():
                    old = json.loads(produced.read_text(encoding='utf-8'))
                    if (old.get('schema') != 'q-partial-run-v1' or 'row' not in old or
                            old.get('inputBinding') != binding or old.get('rootSHA256') != inputs.digest(root)):
                        raise ValueError('Existing output belongs to different inputs')
                    continue
                row = ask_each_g.evaluate(root)
                publish(produced, {'schema': 'q-partial-run-v1', 'inputBinding': binding,
                                   'rootSHA256': inputs.digest(root), 'row': row})
            else:
                doc = json.loads(produced.read_text(encoding='utf-8'))
                if (doc.get('schema') != 'q-partial-run-v1' or doc.get('inputBinding') != binding or
                        doc.get('rootSHA256') != inputs.digest(root)):
                    raise ValueError('Output does not match prepared inputs')
                if checked.exists():
                    old = json.loads(checked.read_text(encoding='utf-8'))
                    if (old.get('schema') != 'q-partial-check-v1' or
                            old.get('outputSHA256') != inputs.digest(doc) or
                            old.get('evidence', {}).get('status') != 'PASS_INDEPENDENT_PARTIAL_ARITHMETIC'):
                        raise ValueError('Existing check does not match output')
                    continue
                evidence = ask_each_g_reference.verify(root, doc['row'])
                publish(checked, {'schema': 'q-partial-check-v1', 'outputSHA256': inputs.digest(doc),
                                  'evidence': evidence})
        return {'phase': args.phase, 'roots': len(wanted), 'scope': 'partial contributions only'}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
