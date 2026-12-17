"""Prepare and independently check source-bound optimization-grid roots."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('prepare', 'produce', 'check'))
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--setting', required=True)
    p.add_argument('--only', help='Comma-separated schedule:root coordinates')
    p.add_argument('--node', default='node')
    args = p.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    from threadpoolctl import threadpool_limits
    from src.design_validation import (optimization_roots, optimization_timing, perturbed_tutoring_reference,
                                       first_shown, first_shown_reference)
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards import inputs, six_card_root
    _require_ignored(args.output, ROOT)
    recipe_path = ROOT / 'configs/optimization_grid.json'
    recipe = json.loads(recipe_path.read_text())
    specs = optimization_roots.specifications(recipe)
    if args.setting not in specs:
        raise ValueError('Unknown frozen setting')
    with threadpool_limits(limits=1):
        node = shutil.which(args.node)
        if node is None:
            raise ValueError('Node executable not found')
        binding, original = inputs.load(args.inputs, ROOT / 'configs/strategy_cards.json', node=args.node)
        if binding['runtime'] != inputs.runtime():
            raise ValueError('Original runtime differs')
        roots = optimization_roots.generate(original, args.setting, recipe, args.node)
        check = perturbed_tutoring_reference.verify(original, roots, args.setting, specs[args.setting], args.node)
        sources = [Path(__file__), recipe_path, *sorted((ROOT / 'src').rglob('*.py')),
                   *sorted((ROOT / 'src').rglob('*.cjs'))]
        identity = {'baseline': binding, 'setting': args.setting, 'recipe': recipe,
                    'nodeSHA256': inputs.file_sha(node),
                    'sourceSHA256': {x.relative_to(ROOT).as_posix(): inputs.file_sha(x) for x in sources},
                    'rootsSHA256': inputs.digest(roots), 'transformCheck': check,
                    'scope': 'fresh fixed-grid roots; no historical identity or independent holdout'}
        directory = args.output / args.setting
        inputs.write(directory / 'binding.json', identity)
        inputs.write(directory / 'roots.json', roots)
        if args.phase == 'prepare':
            return {'status': 'PREPARED', 'setting': args.setting, 'roots': 90}
        indexed = {(r['id'][1], r['id'][2]): r for r in roots}
        selected = set(indexed) if args.only is None else {tuple(map(int, x.split(':'))) for x in args.only.split(',')}
        if not selected <= set(indexed) or (args.only is not None and len(selected) != len(args.only.split(','))):
            raise ValueError('Unknown or duplicate root selection')
        unresolved = []
        for key in sorted(selected):
            root = indexed[key]
            path = directory / ('root_%d_%d.json' % key)
            if args.phase == 'produce' and not path.exists():
                inputs.write(path, {'schema': 'optimization-six-root-v1', 'bindingSHA256': inputs.digest(identity),
                                    'rootSHA256': inputs.digest(root), 'six': six_card_root.evaluate(root),
                                    'first': first_shown.evaluate(root)})
            document = json.loads(path.read_text())
            if (document.get('schema') != 'optimization-six-root-v1' or
                    document.get('bindingSHA256') != inputs.digest(identity) or
                    document.get('rootSHA256') != inputs.digest(root)):
                raise ValueError('Changed optimization root binding')
            if document['six']['status'] != 'CHECKED_CONDITIONAL_ROOT':
                unresolved.append(list(key))
            if args.phase == 'check':
                pcheck = six_card_root.verify(root, document['six'])
                fcheck = first_shown_reference.check(root, document['first'])
                if document['six']['status'] == 'CHECKED_CONDITIONAL_ROOT':
                    optimization_timing.extract(root, document['six'], document['first'])
                inputs.write(directory / ('root_%d_%d.check.json' % key),
                             {'sourceSHA256': inputs.digest(document), 'six': pcheck, 'first': fcheck})
        return {'status': 'EXECUTED_WITH_UNRESOLVED' if unresolved else 'EXECUTED',
                'setting': args.setting, 'phase': args.phase, 'unresolved': unresolved,
                'roots': len(selected), 'historicalParity': False}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
