"""Conditionally reduce a supplied, content-bound 30-cell trial dataset."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.design_validation import figure4_folds as producer, figure4_folds_reference as reader
from src.design_validation.c5_public_reproduction import _require_ignored

PRICES = ('rho_0', 'rho_0.00001', 'rho_0.0001', 'rho_0.001',
          'rho_geometric_0.001_0.01', 'rho_0.01')


def calculate(data):
    if data.get('schema') != 'figure4-trial-rows-v1' or type(data.get('cells')) is not list:
        raise ValueError('Expected supplied trial dataset')
    expected = {(f'C{c}', price) for c in range(1, 6) for price in PRICES}
    indexed = {(cell['condition'], cell['price']): cell for cell in data['cells']}
    if len(indexed) != len(data['cells']) or set(indexed) != expected:
        raise ValueError('Expected exactly 30 distinct condition-price cells')
    output = []
    for key in sorted(expected):
        cell = indexed[key]
        epoch = cell['epoch']
        if type(epoch) is not str or not epoch:
            raise ValueError('Explicit numerical epoch required')
        schedules = cell['schedules']
        if type(schedules) is not list or len(schedules) != 9:
            raise ValueError('Nine schedules required')
        p_folds, r_folds = [], []
        for schedule in schedules:
            variant, block, reps, rows = (schedule[k] for k in ('variant', 'block', 'replicates', 'rows'))
            if any((r.get('condition'), r.get('price'), r.get('epoch')) != (*key, epoch) for r in rows):
                raise ValueError('Trial source identity differs from cell')
            p = producer.compute_fold(rows, variant, block, key[1], replicates=reps)
            r = reader.read_fold(rows, variant=variant, block=block, price=key[1], replicates=reps)
            if (p['variant'], p['block'], p['price'], p['replicateIds'], p['nBeforeTies'],
                p['nAfterTies'], p['tieIDs'], p['defined'], p['reason'], p['rank'], p['slope']) != (
                r['variant'], r['block'], r['price'], r['replicateIds'], r['beforeTies'],
                r['nonTies'], r['ties'], r['status'] == 'defined', r['reason'], r['rank'], r['slope']):
                raise ValueError('Independent fold readers disagree')
            p_folds.append(p)
            r_folds.append(r)
        p_summary, r_summary = producer.reduce_schedules(p_folds), reader.read_schedules(r_folds)
        if p_summary != r_summary:
            raise ValueError('Independent nine-schedule reductions disagree')
        output.append({'condition': key[0], 'price': key[1], 'epoch': epoch,
                       'folds': p_folds, 'summary': p_summary})
    return {'schema': 'figure4-conditional-reduction-v1', 'cells': output,
            'scope': 'conditional on supplied trial rows; their source and epoch are not authenticated',
            'errorBar': 'square root of sampleVariance; nine fixed schedules, not CI or SE'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.sha256:
        raise ValueError('Supplied input bytes do not match hash')
    result = calculate(json.loads(raw))
    result['inputSHA256'] = args.sha256
    _require_ignored(args.output, ROOT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, sort_keys=True)
        stream.write('\n')
    print(json.dumps({'status': 'PASS_CONDITIONAL', 'cells': len(result['cells'])}))


if __name__ == '__main__':
    main()
