"""Fresh ideal F1 one-report events and a conditional one-root reduction."""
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
    p.add_argument('phase', choices=('event', 'reduce'))
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--slot', type=int, choices=(0, 1))
    p.add_argument('--report', type=int, choices=range(1, 101))
    p.add_argument('--node', default='node')
    args = p.parse_args()
    if args.phase == 'event' and (args.slot is None or args.report is None):
        p.error('event requires slot and report')
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    from fractions import Fraction as F
    from threadpoolctl import threadpool_limits
    from src.design_validation import (f1_callbacks, ideal_f1, ideal_f1_reference,
                                       f3_storage, f3_stream, f3_stream_reference)
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards import ask_each_g, inputs

    _require_ignored(args.output, ROOT)
    with threadpool_limits(limits=1):
        binding, roots = inputs.load(args.inputs, ROOT / 'configs/strategy_cards.json', node=args.node)
        if binding['runtime'] != inputs.runtime():
            raise ValueError('Runtime differs from prepared roots')
        chosen = [root for root in roots if root['id'] == ['C3', 0, 1]]
        if len(chosen) != 1:
            raise ValueError('Exactly one C3/0/1 root required')
        root = chosen[0]
        node = shutil.which(args.node)
        if node is None:
            raise ValueError('Node executable not found')
        sources = [Path(__file__), ROOT / 'configs/strategy_cards.json',
                   *sorted((ROOT / 'src').rglob('*.py')), *sorted((ROOT / 'src').rglob('*.cjs'))]
        identity = {'rootSHA256': inputs.digest(root), 'baselineBinding': binding,
                    'nodeSHA256': inputs.file_sha(node),
                    'sourceSHA256': {x.relative_to(ROOT).as_posix(): inputs.file_sha(x) for x in sources},
                    'lawContract': 'fair physical slot; one conditionally generated report; fixed recipient latent',
                    'scope': 'fresh ideal conditional member; not historical fixed-key or human timing'}
        args.output.mkdir(parents=True, exist_ok=True)
        inputs.write(args.output / 'binding.json', identity)
        if args.phase == 'reduce':
            for slot in (0, 1):
                for report in range(1, 101):
                    directory = args.output / ('slot%d_report%03d' % (slot, report))
                    if not (directory / 'partial.json').is_file() or not (directory / 'evidence.jsonl').is_file():
                        return {'status': 'UNKNOWN_INCOMPLETE', 'slot': slot, 'report': report, 'ranking': None}
        priors, channel = ideal_f1.laws(root)
        evaluate, check_g, payoff, reference_payoff = f1_callbacks.adapters(root)
        def sides(slot, report):
            return ideal_f1.event(root, priors, channel, slot, report)
        def verify(slot, report, partial, evidence):
            asked, other = sides(slot, report)
            return f3_stream_reference.receive(asked, other, slot, report, evidence, partial, check_g, reference_payoff)
        if args.phase == 'event':
            slot, report = args.slot, args.report
            stem = 'slot%d_report%03d' % (slot, report)
            intent = {'bindingSHA256': inputs.digest(identity), 'order': slot, 'firstReport': report}
            def produce(path):
                asked, other = sides(slot, report)
                return f3_stream.produce(asked, other, slot, report, evaluate, payoff, path)
            mode = f3_storage.run(args.output, stem, intent, produce,
                                  lambda value, path: verify(slot, report, value, path), f3_stream._encode)
            return {'status': 'PASS_CONDITIONAL_EVENT', 'slot': slot, 'report': report, 'mode': mode}
        events = []
        for slot in (0, 1):
            for report in range(1, 101):
                directory = args.output / ('slot%d_report%03d' % (slot, report))
                partial, evidence = directory / 'partial.json', directory / 'evidence.jsonl'
                if not partial.is_file() or not evidence.is_file():
                    return {'status': 'UNKNOWN_INCOMPLETE', 'slot': slot, 'report': report, 'ranking': None}
                data = json.loads(partial.read_text())
                if (data['bindingSHA256'] != inputs.digest(identity) or data['order'] != slot or
                        data['firstReport'] != report):
                    raise ValueError('Event identity differs')
                checked = verify(slot, report, data['producer'], evidence)
                if f3_stream._encode(checked) != data['reader']:
                    raise ValueError('Event reader differs')
                events.append({'order': slot, 'firstReport': report, **data['producer']})
        task = root['task']
        base, scale = F(task['gpa_baseline']), F(task['gpa_scale'])
        lo = ask_each_g._utility(0, 100, task['total_millihours'])[0]
        hi = ask_each_g._utility(1000, 1, task['total_millihours'])[1]
        support = (2*base + 2*scale*lo, 2*base + 2*scale*hi)
        result = ideal_f1.reduce_events(events, support)
        result['independentCheck'] = ideal_f1_reference.verify(events, result, support)
        result['bindingSHA256'] = inputs.digest(identity)
        inputs.write(args.output / 'root.json', result)
        return {'status': 'PASS_CONDITIONAL_ROOT', 'historicalParity': False}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
