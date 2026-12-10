"""Check fresh adaptive no-question identities without drawing report paths."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('produce', 'check', 'aggregate'))
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/strategy_cards.json')
    parser.add_argument('--only', help='Comma-separated prepared C1/C2/C4 roots')
    parser.add_argument('--node', default='node')
    args = parser.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    sys.path.insert(0, str(ROOT))
    from threadpoolctl import threadpool_limits
    from reproduce_ask_lower import publish
    from src.design_validation.strategy_cards import inputs, adaptive_initial, adaptive_initial_reference
    with threadpool_limits(limits=1):
        binding, roots = inputs.load(args.inputs, args.config, node=args.node)
        if binding['runtime'] != inputs.runtime():
            raise ValueError('Execution runtime differs from prepared inputs')
        eligible = [root for root in roots if root['id'][0] in ('C1', 'C2', 'C4')]
        indexed = {':'.join(map(str, root['id'])): root for root in eligible}
        if len(indexed) != len(eligible):
            raise ValueError('Duplicate prepared root')
        selected = list(indexed) if not args.only else args.only.split(',')
        if not selected:
            raise ValueError('Prepare at least one C1/C2/C4 root before running this route')
        if len(set(selected)) != len(selected) or any(key not in indexed for key in selected):
            raise ValueError('Selection must contain distinct prepared C1/C2/C4 roots')
        if args.phase == 'aggregate' and (args.only or len(indexed) != 270):
            raise ValueError('Aggregate requires all 270 prepared roots')
        args.output.mkdir(parents=True, exist_ok=True)
        statuses = {}
        for key in selected:
            root = indexed[key]
            filename = key.replace(':', '_')
            path, check = args.output / (filename + '.json'), args.output / (filename + '.check.json')
            if args.phase == 'produce' and not path.exists():
                publish(path, {'schema': 'adaptive-initial-root-v1', 'inputBinding': binding,
                               'rootSHA256': inputs.digest(root), 'row': adaptive_initial.evaluate(root)})
            doc = json.loads(path.read_text(encoding='utf-8'))
            if (set(doc) != {'schema', 'inputBinding', 'rootSHA256', 'row'} or
                    doc.get('schema') != 'adaptive-initial-root-v1' or doc.get('inputBinding') != binding or
                    doc.get('rootSHA256') != inputs.digest(root)):
                raise ValueError('Output does not match prepared root')
            if args.phase == 'produce':
                continue
            independent = adaptive_initial_reference.verify(root, doc['row'])
            evidence = {'schema': 'adaptive-initial-check-v1', 'outputSHA256': inputs.digest(doc),
                        'independent': independent}
            if args.phase == 'check' and not check.exists():
                publish(check, evidence)
            if json.loads(check.read_text(encoding='utf-8')) != evidence:
                raise ValueError('Missing or mismatched initial check')
            statuses[key] = independent['status']
        if args.phase == 'aggregate':
            unresolved = {k: v for k, v in statuses.items() if v != 'PASS_INDEPENDENT_CURRENT_ROOT_ALIAS'}
            result = {'phase': 'aggregate', 'status': 'UNRESOLVED' if unresolved else 'CHECKED_270',
                      'bindingSHA256': inputs.digest(binding), 'rootCount': len(statuses),
                      'unresolved': unresolved, 'scope': 'fresh initial roots; not historical parity',
                      'costScope': 'partial-event only; additional personal costs unmodeled'}
            destination = args.output / 'summary.json'
            if destination.exists():
                if json.loads(destination.read_text(encoding='utf-8')) != result:
                    raise ValueError('Existing summary differs from checked roots')
            else:
                publish(destination, result)
            return result
        return {'phase': args.phase, 'roots': len(selected), 'statuses': statuses}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
