"""Recheck aligned C3/0/1 ideal inputs and compare at zero personal-time price."""
import argparse
from fractions import Fraction as F
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'six', 'f1', 'f3', 'pi', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--node', default='node')
    args = p.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    from threadpoolctl import threadpool_limits
    from src.design_validation import ideal_comparison, ideal_comparison_reference, perfect_information_reference
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards import inputs, six_card_root
    _require_ignored(args.output, ROOT)
    required = [args.f1 / 'root.json', args.f3 / 'root.json', args.pi, args.six / 'C3_0_1.json']
    if any(not path.is_file() for path in required):
        return {'status': 'UNKNOWN_INCOMPLETE', 'ranking': None}
    with threadpool_limits(limits=1):
        binding, roots = inputs.load(args.inputs, ROOT / 'configs/strategy_cards.json', node=args.node)
        if binding['runtime'] != inputs.runtime():
            raise ValueError('Runtime differs from prepared roots')
        found = [r for r in roots if r['id'] == ['C3', 0, 1]]
        if len(found) != 1:
            raise ValueError('Exactly one original C3/0/1 root required')
        root = found[0]
        # These public reducers reopen and independently check every event/shard.
        for filename, directory, extra in (('reproduce_ideal_f1.py', args.f1, []),
                                            ('reproduce_ideal_f3.py', args.f3, ['--root', 'C3:0:1'])):
            run = subprocess.run([sys.executable, str(ROOT / 'scripts' / filename), 'reduce', '--inputs',
                                  str(args.inputs), '--output', str(directory), '--node', args.node, *extra],
                                 cwd=ROOT, text=True, capture_output=True, check=True)
            if json.loads(run.stdout).get('status') != 'PASS_CONDITIONAL_ROOT':
                return {'status': 'UNKNOWN_INCOMPLETE', 'ranking': None}
        values = {}
        for label, directory, schema in (('F1', args.f1, 'ideal-f1-conditional-root-v1'),
                                          ('F3', args.f3, 'ideal-f3-conditional-root-v1')):
            meta = json.loads((directory / 'binding.json').read_text())
            document = json.loads((directory / 'root.json').read_text())
            if (meta['rootSHA256'] != inputs.digest(root) or meta['baselineBinding'] != binding or
                    document['bindingSHA256'] != inputs.digest(meta) or document['schema'] != schema or
                    document['sharedFailureUpper'] != '1' or document['independentCheck']['status'] != 'PASS'):
                raise ValueError('Ideal root binding or independent check differs: ' + label)
            values[label] = document['idealSuccessGPA']
        qdoc = json.loads((args.six / 'C3_0_1.json').read_text())
        if (qdoc.get('schema') != 'six-card-root-v1' or qdoc.get('inputBinding') != binding or
                qdoc.get('rootSHA256') != inputs.digest(root)):
            raise ValueError('Q root binding differs')
        six_card_root.verify(root, qdoc['row'])
        q = qdoc['row']['Q']
        if len(q['byOrder']) != 2 or any(F(row['unresolved'][1]) != 0 for row in q['byOrder']):
            return {'status': 'UNKNOWN_UNRESOLVED_Q', 'ranking': None}
        values['Q'] = [str(sum((F(row['gpa'][i]) for row in q['byOrder']), F())) for i in (0, 1)]
        pi = json.loads(args.pi.read_text())
        if (pi.get('schema') != 'ideal-four-five-information-relaxations-v1' or
                pi.get('rootSHA256') != inputs.digest(root) or pi.get('inputBinding') != binding or
                pi.get('historicalParity') is not False or len(pi['rows']) != 2):
            raise ValueError('PI source binding differs')
        for expected, entry in zip((4, 5), pi['rows']):
            row = entry['producer']
            if row['paidCount'] != expected:
                raise ValueError('PI count differs')
            perfect_information_reference.verify(root, row)
            values['PI' + str(expected)] = row['GPAInterval']
        result = ideal_comparison.compare(values)
        result['independentCheck'] = ideal_comparison_reference.verify(values, result)
        result['rootSHA256'] = inputs.digest(root)
        result['baselineBinding'] = binding
        result['inputSHA256'] = {str(i): inputs.file_sha(path) for i, path in enumerate(required)}
        files = (Path(__file__), Path(ideal_comparison.__file__), Path(ideal_comparison_reference.__file__),
                 Path(perfect_information_reference.__file__))
        result['sourceSHA256'] = {x.relative_to(ROOT).as_posix(): inputs.file_sha(x) for x in files}
        inputs.write(args.output, result)
        return {'status': 'PASS_CONDITIONAL_COMPARISON', 'historicalParity': False}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
