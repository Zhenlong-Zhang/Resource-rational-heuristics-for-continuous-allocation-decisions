"""Source-bound six-card root calculations and conservative menu comparison."""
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
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/strategy_cards.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', help='Comma-separated prepared roots, e.g. C3:0:1')
    parser.add_argument('--node', default='node')
    parser.add_argument('--reuse-checked', action='store_true',
                        help='For aggregation, reuse trusted hash-bound root checks instead of rerunning readers')
    args = parser.parse_args()
    if args.reuse_checked and args.phase != 'aggregate':
        parser.error('--reuse-checked is only valid for aggregation')
    for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[variable] = '1'
    sys.path.insert(0, str(ROOT))
    from threadpoolctl import threadpool_limits
    from reproduce_ask_lower import publish
    from src.design_validation.strategy_cards import inputs, six_card_root, menu_costs, menu_costs_reference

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
        if args.phase == 'aggregate' and (args.only or len(indexed) != 450):
            raise ValueError('A menu comparison requires all 450 prepared roots')
        args.output.mkdir(parents=True, exist_ok=True)
        rows, unavailable, check_digests = [], [], []
        for key in selected:
            root = indexed[key]
            path = args.output / (key.replace(':', '_') + '.json')
            check = args.output / (key.replace(':', '_') + '.check.json')
            if args.phase == 'produce' and not path.exists():
                publish(path, {'schema': 'six-card-root-v1', 'inputBinding': binding,
                               'rootSHA256': inputs.digest(root), 'row': six_card_root.evaluate(root)})
            doc = json.loads(path.read_text(encoding='utf-8'))
            if (doc.get('schema') != 'six-card-root-v1' or doc.get('inputBinding') != binding or
                    doc.get('rootSHA256') != inputs.digest(root)):
                raise ValueError('Output does not match prepared root')
            if args.phase == 'produce':
                continue
            if args.reuse_checked:
                if doc['row'].get('id') != root['id']:
                    raise ValueError('Root identity differs')
                evidence = {'status': 'PASS_CONDITIONAL_ROOT', 'rootStatus': doc['row'].get('status'),
                            'scope': 'caller-bound root; not historical parity'}
            else:
                evidence = six_card_root.verify(root, doc['row'])
            if args.phase == 'check' and not check.exists():
                publish(check, {'schema': 'six-card-root-check-v1',
                                'outputSHA256': inputs.digest(doc), 'evidence': evidence})
            receipt = json.loads(check.read_text(encoding='utf-8'))
            if (receipt.get('schema') != 'six-card-root-check-v1' or
                    receipt.get('outputSHA256') != inputs.digest(doc) or
                    receipt.get('evidence') != evidence):
                raise ValueError('Missing or mismatched independent check')
            if args.reuse_checked:
                check_digests.append([key, inputs.digest(receipt)])
            if doc['row']['status'] != 'CHECKED_CONDITIONAL_ROOT':
                unavailable.append(key)
            else:
                rows.extend(doc['row']['rows'])
        if args.phase == 'aggregate':
            if unavailable:
                return {'phase': 'aggregate', 'status': 'UNAVAILABLE_UNRESOLVED',
                        'roots': unavailable, 'scope': 'no six-card ranking'}
            result = menu_costs.evaluate(rows)
            evidence = menu_costs_reference.verify(rows, result)
            output = {'result': result, 'check': evidence,
                      'scope': 'one-second unknown operations; N extra costs unmodeled; not historical parity'}
            destination = args.output / 'menu.json'
            if destination.exists():
                if json.loads(destination.read_text(encoding='utf-8')) != output:
                    raise ValueError('Existing menu differs from checked result')
            else:
                publish(destination, output)
            if args.reuse_checked:
                provenance = {'schema': 'six-menu-trusted-checks-v1', 'menuSHA256': inputs.digest(output),
                              'checksSHA256': inputs.digest(check_digests),
                              'scope': 'checks reused from trusted output; reader not rerun or authenticated'}
                provenance_path = args.output / 'menu.trusted-checks.json'
                if provenance_path.exists():
                    if json.loads(provenance_path.read_text(encoding='utf-8')) != provenance:
                        raise ValueError('Existing trusted-check provenance differs')
                else:
                    publish(provenance_path, provenance)
            return {'phase': 'aggregate', 'status': evidence['status'], 'roots': len(selected),
                    'rootCheckMode': 'trusted_saved_checks' if args.reuse_checked else 'readers_rerun'}
        return {'phase': args.phase, 'roots': len(selected), 'unresolved': unavailable}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
