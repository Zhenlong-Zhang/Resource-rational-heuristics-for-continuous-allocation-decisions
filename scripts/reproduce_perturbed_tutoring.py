"""Generate and check first-displayed six-card roots for changed C2/C3 priors."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('prepare', 'produce', 'check'))
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--variant', choices=('C2-gap', 'C3-gap', 'C3-wide', 'C3-both'), required=True)
    p.add_argument('--only', help='Comma-separated variant:main coordinates, e.g. 0:1')
    p.add_argument('--node', default='node')
    args = p.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    from threadpoolctl import threadpool_limits
    from src.design_validation import (perturbed_tutoring as changed, perturbed_tutoring_reference as ref,
                                       first_shown, first_shown_reference, first_shown_menu)
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards import inputs, six_card_root

    _require_ignored(args.output, ROOT)
    config = ROOT / 'configs/perturbed_tutoring_conditions.json'
    recipe = json.loads(config.read_text())
    if (recipe['schema'] != 'perturbed-tutoring-conditions-v1' or recipe['assessment_cap'] != 20 or
            recipe['variants'] != changed.EXPECTED):
        raise ValueError('Unexpected perturbation configuration')
    spec = recipe['variants'][args.variant]
    files = [config, Path(changed.__file__), Path(ref.__file__), Path(__file__),
             Path(first_shown.__file__), Path(first_shown_reference.__file__), Path(first_shown_menu.__file__),
             Path(changed.__file__).with_name('perturbed_tutoring_source.cjs')]
    with threadpool_limits(limits=1):
        baseline_binding, baseline = inputs.load(args.inputs, ROOT / 'configs/strategy_cards.json', node=args.node)
        if baseline_binding['runtime'] != inputs.runtime():
            raise ValueError('Runtime differs from prepared baseline')
        roots = changed.generate(baseline, args.variant, spec, args.node)
        evidence = ref.verify(baseline, roots, args.variant, spec, args.node)
        binding = {'baseline': baseline_binding, 'variant': args.variant, 'recipe': recipe,
                   'sourceSHA256': {x.relative_to(ROOT).as_posix(): inputs.file_sha(x) for x in files},
                   'rootsSHA256': inputs.digest(roots), 'transformCheck': evidence,
                   'scope': 'fresh perturbation; not historical numerical parity or a holdout'}
        directory = args.output / args.variant
        inputs.write(directory / 'binding.json', binding)
        inputs.write(directory / 'roots.json', roots)
        if args.phase == 'prepare':
            return {'status': 'PREPARED', 'variant': args.variant, 'roots': len(roots)}
        selected = {tuple(map(int, x.split(':'))) for x in args.only.split(',')} if args.only else None
        indexed = {(r['id'][1], r['id'][2]): r for r in roots}
        if selected is not None and (len(selected) != len(args.only.split(',')) or not selected <= set(indexed)):
            raise ValueError('Invalid or duplicate selected coordinates')
        unresolved = []
        for key, root in indexed.items():
            if selected is not None and key not in selected:
                continue
            path = directory / ('root_%d_%d.json' % key)
            if args.phase == 'produce' and not path.exists():
                six = six_card_root.evaluate(root)
                first = first_shown.evaluate(root)
                inputs.write(path, {'schema': 'perturbed-six-root-v1', 'bindingSHA256': inputs.digest(binding),
                                    'rootSHA256': inputs.digest(root), 'six': six, 'first': first})
            doc = json.loads(path.read_text())
            if (doc['schema'] != 'perturbed-six-root-v1' or doc['bindingSHA256'] != inputs.digest(binding)
                    or doc['rootSHA256'] != inputs.digest(root)):
                raise ValueError('Changed root, source or binding')
            if doc['six']['status'] != 'CHECKED_CONDITIONAL_ROOT':
                unresolved.append(list(key))
            if args.phase == 'check':
                six_check = six_card_root.verify(root, doc['six'])
                first_check = first_shown_reference.check(root, doc['first'])
                if doc['six']['status'] == 'CHECKED_CONDITIONAL_ROOT':
                    first_shown_menu.combine(root, doc['six'], doc['first'])
                inputs.write(directory / ('root_%d_%d.check.json' % key),
                             {'sourceSHA256': inputs.digest(doc), 'six': six_check, 'first': first_check})
        return {'status': 'EXECUTED_WITH_UNRESOLVED' if unresolved else 'EXECUTED', 'phase': args.phase,
                'variant': args.variant, 'unresolved': unresolved,
                'roots': len(selected) if selected is not None else len(roots), 'historicalParity': False}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
