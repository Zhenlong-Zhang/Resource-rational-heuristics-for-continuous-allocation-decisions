"""Fresh ideal F3 shard evaluation and conditional one-root reduction."""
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
    p.add_argument('phase', choices=('shard', 'reduce'))
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--root', required=True, help='Original root C3:0:1')
    p.add_argument('--order', type=int, choices=(0, 1))
    p.add_argument('--first-report', type=int, choices=range(1, 101))
    p.add_argument('--node', default='node')
    args = p.parse_args()
    if args.phase == 'shard' and (args.order is None or args.first_report is None):
        p.error('shard requires order and first report')
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    from fractions import Fraction as F
    from threadpoolctl import threadpool_limits
    from src.design_validation import (f3_callbacks, f3_conditional, f3_conditional_reference,
                                       f3_context, f3_storage, f3_stream, f3_stream_reference)
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards import ask_each_g, inputs

    _require_ignored(args.output, ROOT)
    with threadpool_limits(limits=1):
        binding, roots = inputs.load(args.inputs, ROOT / 'configs/strategy_cards.json', node=args.node)
        if binding['runtime'] != inputs.runtime():
            raise ValueError('Runtime differs from prepared roots')
        chosen = [r for r in roots if ':'.join(map(str, r['id'])) == args.root]
        if len(chosen) != 1:
            raise ValueError('Exactly one prepared root required')
        root = chosen[0]
        node = shutil.which(args.node)
        if node is None:
            raise ValueError('Node executable not found')
        sources = [Path(__file__), ROOT / 'configs/strategy_cards.json',
                   *sorted((ROOT / 'src').rglob('*.py')), *sorted((ROOT / 'src').rglob('*.cjs'))]
        identity = {'rootSHA256': inputs.digest(root), 'baselineBinding': binding,
                    'nodeSHA256': inputs.file_sha(node),
                    'sourceSHA256': {x.relative_to(ROOT).as_posix(): inputs.file_sha(x) for x in sources},
                    'lawContract': 'fixed latent per recipient; conditionally independent repeated reports; '
                                   'fair alternating order; directed real-exp finite law',
                    'scope': 'fresh ideal conditional member; not historical fixed-key or human timing'}
        args.output.mkdir(parents=True, exist_ok=True)
        inputs.write(args.output / 'binding.json', identity)
        evaluate, check_g, payoff, reference_payoff = f3_callbacks.adapters(root)

        def verify(order, first, partial, evidence):
            two, one = f3_context.sides(root, order, first, node)
            return f3_stream_reference.receive(two, one, order, first, evidence, partial, check_g, reference_payoff)

        if args.phase == 'shard':
            order, first = args.order, args.first_report
            stem = 'order%d_first%03d' % (order, first)
            intent = {'bindingSHA256': inputs.digest(identity), 'order': order, 'firstReport': first}
            def produce(path):
                two, one = f3_context.sides(root, order, first, node)
                return f3_stream.produce(two, one, order, first, evaluate, payoff, path)
            mode = f3_storage.run(args.output, stem, intent, produce,
                                  lambda value, path: verify(order, first, value, path), f3_stream._encode)
            return {'status': 'PASS_CONDITIONAL_SHARD', 'order': order, 'firstReport': first, 'mode': mode}

        shards = []
        for order in (0, 1):
            for first in range(1, 101):
                stem = 'order%d_first%03d' % (order, first)
                partial = args.output / stem / 'partial.json'
                evidence = args.output / stem / 'evidence.jsonl'
                if not partial.is_file() or not evidence.is_file():
                    return {'status': 'UNKNOWN_INCOMPLETE', 'missing': stem, 'ranking': None}
                data = json.loads(partial.read_text())
                if data['bindingSHA256'] != inputs.digest(identity) or data['order'] != order or data['firstReport'] != first:
                    raise ValueError('Shard identity differs')
                checked = verify(order, first, data['producer'], evidence)
                if f3_stream._encode(checked) != data['reader']:
                    raise ValueError('Shard reader differs')
                shards.append({'order': order, 'firstReport': first, **data['producer']})
        task = root['task']
        baseline, scale = F(task['gpa_baseline']), F(task['gpa_scale'])
        lo = ask_each_g._utility(0, 100, task['total_millihours'])[0]
        hi = ask_each_g._utility(1000, 1, task['total_millihours'])[1]
        result = f3_conditional.reduce_shards(shards, lambda shard: True,
                                              (2*baseline+2*scale*lo, 2*baseline+2*scale*hi))
        result['independentCheck'] = f3_conditional_reference.verify(
            shards, result, (2*baseline+2*scale*lo, 2*baseline+2*scale*hi))
        result['bindingSHA256'] = inputs.digest(identity)
        inputs.write(args.output / 'root.json', result)
        return {'status': 'PASS_CONDITIONAL_ROOT', 'historicalParity': False,
                'scope': 'ideal success conditioned on locally certified paths; actual shared failure remains q=1'}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
