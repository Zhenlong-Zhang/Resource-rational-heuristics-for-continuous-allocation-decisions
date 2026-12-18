"""Generate and independently check one fresh multi-axis tutoring design."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--condition', choices=('C2', 'C3'), required=True)
    for axis in ('gap', 'prior', 'report', 'fee', 'budget'):
        parser.add_argument('--'+axis, type=float, required=True)
    parser.add_argument('--node', default='node')
    args = parser.parse_args()
    from src.design_validation import tutoring_design_grid, tutoring_design_grid_reference
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards import inputs
    _require_ignored(args.output, ROOT)
    binding, original = inputs.load(args.inputs, ROOT / 'configs/strategy_cards.json', node=args.node)
    if binding['runtime'] != inputs.runtime():
        raise ValueError('Baseline runtime differs')
    parameters = {name: getattr(args, name) for name in ('condition', 'gap', 'prior', 'report', 'fee', 'budget')}
    old_recipe = json.loads((ROOT / 'configs/optimization_grid.json').read_text())
    new_recipe = json.loads((ROOT / 'configs/tutoring_design_grid.json').read_text())
    roots = tutoring_design_grid.generate(original, parameters, old_recipe, new_recipe, args.node)
    check = tutoring_design_grid_reference.verify(original, roots, parameters, args.node)
    source = [Path(__file__), ROOT / 'configs/tutoring_design_grid.json',
              ROOT / 'configs/optimization_grid.json', *sorted((ROOT / 'src').rglob('*.py')),
              *sorted((ROOT / 'src').rglob('*.cjs'))]
    source_binding = {p.relative_to(ROOT).as_posix(): inputs.file_sha(p) for p in source}
    node_path = shutil.which(args.node)
    if node_path is None:
        raise ValueError('Node executable not found')
    inputs.write(args.output, {'schema': 'fresh-tutoring-design-v1', 'parameters': parameters,
                               'baselineBinding': binding, 'sourceSHA256': source_binding,
                               'nodeExecutableSHA256': inputs.file_sha(node_path),
                               'roots': roots, 'check': check,
                               'scope': 'fresh capped task candidates; no scores or historical parity'})
    print(json.dumps({'status': check['status'], 'roots': len(roots)}))


if __name__ == '__main__':
    main()
