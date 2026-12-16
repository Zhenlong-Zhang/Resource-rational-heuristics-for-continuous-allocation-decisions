"""Recheck root outputs and compare eight changed/baseline condition sets."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--baseline-six', type=Path, required=True)
    p.add_argument('--baseline-first', type=Path, required=True)
    p.add_argument('--changed', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--node', default='node')
    args = p.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    from threadpoolctl import threadpool_limits
    from src.design_validation import (perturbed_tutoring as changed, perturbed_tutoring_reference as ref,
                                       first_shown, first_shown_reference, first_shown_menu, perturbed_menu,
                                       perturbed_menu_reference)
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards import inputs, six_card_root
    from reproduce_ask_lower import publish

    _require_ignored(args.output, ROOT)
    with threadpool_limits(limits=1):
        binding, baseline = inputs.load(args.inputs, ROOT / 'configs/strategy_cards.json', node=args.node)
        roster = {(c, v, m) for c in ('C1', 'C2', 'C3', 'C4', 'C5')
                  for v in range(9) for m in range(1, 11)}
        if binding['runtime'] != inputs.runtime() or len(baseline) != 450 or {tuple(x['id']) for x in baseline} != roster:
            raise ValueError('Complete compatible original roots required')
        algorithm = {'producerSHA256': inputs.file_sha(Path(first_shown.__file__)),
                     'readerSHA256': inputs.file_sha(Path(first_shown_reference.__file__))}
        base_rows, unresolved = [], []
        for root in baseline:
            key = '_'.join(map(str, root['id']))
            if not (args.baseline_six / (key + '.json')).is_file() or not (args.baseline_first / (key + '.json')).is_file():
                unresolved.append('baseline:' + key)
                continue
            six = json.loads((args.baseline_six / (key + '.json')).read_text())
            first = json.loads((args.baseline_first / (key + '.json')).read_text())
            if (six.get('schema') != 'six-card-root-v1' or first.get('schema') != 'first-shown-run-v1' or
                    six.get('inputBinding') != binding or first.get('inputBinding') != binding or
                    six.get('rootSHA256') != inputs.digest(root) or first.get('rootSHA256') != inputs.digest(root) or
                    first.get('algorithm') != algorithm):
                raise ValueError('Original root or algorithm mismatch: ' + key)
            six_card_root.verify(root, six['row'])
            first_shown_reference.check(root, first['row'])
            if six['row']['status'] != 'CHECKED_CONDITIONAL_ROOT':
                unresolved.append('baseline:' + key)
            else:
                base_rows.extend(first_shown_menu.combine(root, six['row'], first['row']))
        recipe_path = ROOT / 'configs/perturbed_tutoring_conditions.json'
        recipe = json.loads(recipe_path.read_text())
        if (recipe['schema'] != 'perturbed-tutoring-conditions-v1' or recipe['assessment_cap'] != 20 or
                recipe['variants'] != changed.EXPECTED):
            raise ValueError('Unexpected perturbation configuration')
        files = [recipe_path, Path(changed.__file__), Path(ref.__file__),
                 ROOT / 'scripts/reproduce_perturbed_tutoring.py',
                 Path(first_shown.__file__), Path(first_shown_reference.__file__), Path(first_shown_menu.__file__),
                 Path(changed.__file__).with_name('perturbed_tutoring_source.cjs')]
        rows, variant_bindings = {}, {}
        for name in ('C2-gap', 'C3-gap', 'C3-wide', 'C3-both'):
            directory = args.changed / name
            if not (directory / 'binding.json').is_file():
                rows[name] = []
                unresolved.append(name + ':not_prepared')
                continue
            roots = changed.generate(baseline, name, recipe['variants'][name], args.node)
            evidence = ref.verify(baseline, roots, name, recipe['variants'][name], args.node)
            source = {'baseline': binding, 'variant': name, 'recipe': recipe,
                      'sourceSHA256': {x.relative_to(ROOT).as_posix(): inputs.file_sha(x) for x in files},
                      'rootsSHA256': inputs.digest(roots), 'transformCheck': evidence,
                      'scope': 'fresh perturbation; not historical numerical parity or a holdout'}
            if json.loads((directory / 'binding.json').read_text()) != source:
                raise ValueError('Changed perturbation source binding: ' + name)
            variant_bindings[name] = inputs.digest(source)
            rows[name] = []
            for root in roots:
                path = directory / ('root_%d_%d.json' % (root['id'][1], root['id'][2]))
                if not path.is_file():
                    unresolved.append(name + ':' + str(root['id'][1:]))
                    continue
                doc = json.loads(path.read_text())
                if (doc.get('schema') != 'perturbed-six-root-v1' or doc.get('bindingSHA256') != inputs.digest(source)
                        or doc.get('rootSHA256') != inputs.digest(root)):
                    raise ValueError('Changed perturbed root binding')
                six_card_root.verify(root, doc['six'])
                first_shown_reference.check(root, doc['first'])
                if doc['six']['status'] != 'CHECKED_CONDITIONAL_ROOT':
                    unresolved.append(name + ':' + str(root['id'][1:]))
                else:
                    rows[name].extend(first_shown_menu.combine(root, doc['six'], doc['first']))
        result = perturbed_menu.evaluate(base_rows, rows)
        result['jointCheck'] = perturbed_menu_reference.verify(result, base_rows, rows)
        result['inputBinding'] = binding
        result['variantBindingSHA256'] = variant_bindings
        result['aggregationSourceSHA256'] = {
            x.relative_to(ROOT).as_posix(): inputs.file_sha(x)
            for x in (Path(__file__), Path(perturbed_menu.__file__), Path(perturbed_menu_reference.__file__),
                      Path(first_shown_menu.__file__), ROOT / 'src/design_validation/first_shown_menu_reference.py')}
        result['unresolvedRoots'] = unresolved
        args.output.parent.mkdir(parents=True, exist_ok=True)
        publish(args.output, result)
        unknown = sum(c['status'] == 'UNKNOWN' for c in result['combinations'])
        return {'status': 'PARTIAL_UNKNOWN' if unknown else 'CHECKED_CONDITIONAL', 'unknown': unknown,
                'combinations': len(result['combinations']), 'historicalParity': False}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
