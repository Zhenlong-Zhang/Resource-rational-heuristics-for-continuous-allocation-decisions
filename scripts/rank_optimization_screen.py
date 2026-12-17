"""Recheck and rank a trusted directory of generated optimization cases."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--symbolic-seconds', choices=('1/2', '1', '2'), required=True)
    p.add_argument('--band', type=int, choices=(0, 1), required=True)
    p.add_argument('--trust-local-generated', action='store_true', required=True,
                   help='Cases must be created in a trusted directory by the source-checking screen entry')
    args = p.parse_args()
    from src.design_validation import (optimization_grid, optimization_grid_reference,
                                       optimization_roots, optimization_screen_reference)
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards import inputs
    _require_ignored(args.output, ROOT)
    recipe = json.loads((ROOT / 'configs/optimization_grid.json').read_text())
    specs = optimization_roots.specifications(recipe)
    duration = str(F(args.symbolic_seconds))
    label = {'1/2': 'half', '1': 'one', '2': 'two'}[duration]
    cases, hashes = [], {}
    for c2 in (x for x in specs if specs[x]['condition'] == 'C2'):
        for c3 in (x for x in specs if specs[x]['condition'] == 'C3'):
            path = args.cases / (c2 + '__' + c3 + '__' + label + '.json')
            if not path.is_file():
                continue
            value = json.loads(path.read_text())
            if (value.get('schema') != 'optimization-grid-case-v1' or value.get('c2') != c2 or
                    value.get('c3') != c3 or value.get('symbolicSeconds') != duration):
                raise ValueError('Case identity differs from path')
            if value.get('status') == 'CHECKED_CONDITIONAL':
                if len(value.get('sourceBindings', [])) != 3 or any(not x for x in value['sourceBindings']):
                    raise ValueError('Missing declared source bindings')
                optimization_screen_reference.verify(value['screenInputRows'], value['result'])
            elif value.get('status') != 'UNKNOWN':
                raise ValueError('Invalid case status')
            cases.append(value)
            hashes[path.name] = inputs.file_sha(path)
    result = optimization_grid.rank(cases, recipe, args.band)
    result['independentCheck'] = optimization_grid_reference.verify(cases, result, recipe, args.band)
    result['caseSHA256'] = hashes
    result['sourceTrust'] = 'caller-trusted generated cases; rechecked arithmetic is not input authentication'
    inputs.write(args.output, result)
    return {'status': result['status'], 'designsPresent': len(cases), 'historicalParity': False}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
