"""Recheck source roots and evaluate one parameter-grid price-domain case."""
import argparse
from fractions import Fraction as F
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'baseline-six', 'baseline-first', 'settings', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--c2', required=True)
    p.add_argument('--c3', required=True)
    p.add_argument('--symbolic-seconds', choices=('1/2', '1', '2'), required=True)
    p.add_argument('--node', default='node')
    args = p.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    from threadpoolctl import threadpool_limits
    from src.design_validation import (first_shown, first_shown_reference, optimization_grid,
        optimization_roots, optimization_timing, perturbed_tutoring_reference)
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards import inputs, six_card_root
    _require_ignored(args.output, ROOT)
    recipe_path = ROOT / 'configs/optimization_grid.json'
    recipe = json.loads(recipe_path.read_text())
    specs = optimization_roots.specifications(recipe)
    if args.c2 not in specs or args.c3 not in specs:
        raise ValueError('Unknown setting')
    with threadpool_limits(limits=1):
        node = shutil.which(args.node)
        if node is None:
            raise ValueError('Node executable not found')
        binding, original = inputs.load(args.inputs, ROOT / 'configs/strategy_cards.json', node=args.node)
        roster = {(c, v, m) for c in ('C1', 'C2', 'C3', 'C4', 'C5')
                  for v in range(9) for m in range(1, 11)}
        if (binding['runtime'] != inputs.runtime() or len(original) != 450 or
                {tuple(r['id']) for r in original} != roster):
            raise ValueError('Complete compatible baseline roots required')
        algorithm = {'producerSHA256': inputs.file_sha(Path(first_shown.__file__)),
                     'readerSHA256': inputs.file_sha(Path(first_shown_reference.__file__))}
        unresolved = []
        common_rows = []
        for root in original:
            if root['id'][0] not in ('C1', 'C4', 'C5'):
                continue
            key = '_'.join(map(str, root['id']))
            spath, fpath = args.baseline_six / (key + '.json'), args.baseline_first / (key + '.json')
            if not spath.is_file() or not fpath.is_file():
                unresolved.append('baseline:' + key)
                continue
            six, first = json.loads(spath.read_text()), json.loads(fpath.read_text())
            if (six.get('schema') != 'six-card-root-v1' or first.get('schema') != 'first-shown-run-v1' or
                    six.get('inputBinding') != binding or first.get('inputBinding') != binding or
                    six.get('rootSHA256') != inputs.digest(root) or first.get('rootSHA256') != inputs.digest(root) or
                    first.get('algorithm') != algorithm):
                raise ValueError('Changed baseline source binding')
            six_card_root.verify(root, six['row'])
            first_shown_reference.check(root, first['row'])
            if six['row']['status'] != 'CHECKED_CONDITIONAL_ROOT':
                unresolved.append('baseline:' + key)
            else:
                common_rows.extend(optimization_timing.extract(root, six['row'], first['row']))
        common = {'setting': 'fixed-C1-C4-C5', 'rows': common_rows, 'bindingSHA256': inputs.digest(binding)}
        settings = []
        for name in (args.c2, args.c3):
            directory = args.settings / name
            rows = []
            if not (directory / 'binding.json').is_file():
                unresolved.append(name + ':not_prepared')
                settings.append({'setting': name, 'rows': rows, 'bindingSHA256': None})
                continue
            roots = optimization_roots.generate(original, name, recipe, args.node)
            checked = perturbed_tutoring_reference.verify(original, roots, name, specs[name], args.node)
            sources = [ROOT / 'scripts/reproduce_optimization_roots.py', recipe_path,
                       *sorted((ROOT / 'src').rglob('*.py')), *sorted((ROOT / 'src').rglob('*.cjs'))]
            expected = {'baseline': binding, 'setting': name, 'recipe': recipe,
                        'nodeSHA256': inputs.file_sha(node),
                        'sourceSHA256': {x.relative_to(ROOT).as_posix(): inputs.file_sha(x) for x in sources},
                        'rootsSHA256': inputs.digest(roots), 'transformCheck': checked,
                        'scope': 'fresh fixed-grid roots; no historical identity or independent holdout'}
            if json.loads((directory / 'binding.json').read_text()) != expected:
                raise ValueError('Changed optimization source binding')
            for root in roots:
                path = directory / ('root_%d_%d.json' % (root['id'][1], root['id'][2]))
                if not path.is_file():
                    unresolved.append(name + ':' + str(root['id'][1:]))
                    continue
                doc = json.loads(path.read_text())
                if (doc.get('schema') != 'optimization-six-root-v1' or
                        doc.get('bindingSHA256') != inputs.digest(expected) or
                        doc.get('rootSHA256') != inputs.digest(root)):
                    raise ValueError('Changed optimization root binding')
                six_card_root.verify(root, doc['six'])
                first_shown_reference.check(root, doc['first'])
                if doc['six']['status'] != 'CHECKED_CONDITIONAL_ROOT':
                    unresolved.append(name + ':' + str(root['id'][1:]))
                else:
                    rows.extend(optimization_timing.extract(root, doc['six'], doc['first']))
            settings.append({'setting': name, 'rows': rows, 'bindingSHA256': inputs.digest(expected)})
        admitted = {id(x) for x in (common, *settings)}
        result = optimization_grid.evaluate(common, *settings, args.c2, args.c3, F(args.symbolic_seconds),
                                            recipe, lambda value: id(value) in admitted)
        result['unresolvedRoots'] = unresolved
        result['baselineBindingSHA256'] = inputs.digest(binding)
        inputs.write(args.output, result)
        return {'status': result['status'], 'unresolved': len(unresolved), 'historicalParity': False}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
