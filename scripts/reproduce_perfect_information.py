"""Fresh one-root perfect-information upper relaxations for four/five questions."""
import argparse
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--node', default='node')
    args = p.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    from threadpoolctl import threadpool_limits
    from src.design_validation import perfect_information_bound as producer
    from src.design_validation import perfect_information_reference as reader
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards import inputs
    _require_ignored(args.output, ROOT)
    with threadpool_limits(limits=1):
        binding, roots = inputs.load(args.inputs, ROOT / 'configs/strategy_cards.json', node=args.node)
        if binding['runtime'] != inputs.runtime():
            raise ValueError('Runtime differs from prepared roots')
        found = [root for root in roots if root['id'] == ['C3', 0, 1]]
        if len(found) != 1:
            raise ValueError('Exactly one C3/0/1 root required')
        node = shutil.which(args.node)
        if node is None:
            raise ValueError('Node executable not found')
        files = [Path(__file__), Path(producer.__file__), Path(reader.__file__),
                 *sorted((ROOT / 'src').rglob('*.py')), *sorted((ROOT / 'src').rglob('*.cjs'))]
        result = {'schema': 'ideal-four-five-information-relaxations-v1',
                  'rootSHA256': inputs.digest(found[0]), 'inputBinding': binding, 'nodeSHA256': inputs.file_sha(node),
                  'sourceSHA256': {x.relative_to(ROOT).as_posix(): inputs.file_sha(x) for x in files},
                  'rows': [], 'historicalParity': False,
                  'scope': 'ideal successful paid full-information bounds; no F4/F5 policy or human time'}
        for count in (4, 5):
            row = producer.evaluate(found[0], count)
            result['rows'].append({'producer': row, 'independentCheck': reader.verify(found[0], row)})
        inputs.write(args.output, result)
        return {'status': 'PASS_CONDITIONAL_BOUND', 'root': found[0]['id'], 'historicalParity': False}


if __name__ == '__main__':
    import json
    print(json.dumps(main(), sort_keys=True))
