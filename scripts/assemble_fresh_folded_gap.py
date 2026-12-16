#!/usr/bin/env python3
"""Assemble complete fresh fragments into the conditional 30-cell input."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.design_validation import (c5_public_reproduction as io, fresh_folded_gap,
                                   figure4_folds, figure4_folds_reference)


def load(path, digest):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('Input fragment bytes differ from supplied digest')
    return json.loads(raw)


def assemble(fragments, paid):
    expected_noask = {(c, price) for c in ('C1', 'C2', 'C4') for price in fresh_folded_gap.PRICES}
    expected_noask |= {('C3', fresh_folded_gap.PRICE), ('C5', fresh_folded_gap.PRICE)}
    cells, identities, noask_pairs, provenance = {}, {}, {}, []
    for value in fragments:
        key = (value['condition'], value['price'])
        if (value.get('schema') != 'fresh-folded-gap-fragment-v1' or value.get('historicalEquivalence') is not False or
                key not in expected_noask or key in cells or len(value['schedules']) != 9):
            raise ValueError('Invalid or duplicate no-question fragment')
        schedules = value['schedules']
        if {s['variant'] for s in schedules} != set(range(9)) or any(s['block'] != 0 for s in schedules):
            raise ValueError('Incomplete no-question schedule roster')
        identity = (value['randomization'], value['runtime'], value['sourceSHA256'],
                    value.get('preparedBindingSHA256'), value.get('lookupSHA256'), value.get('latentSHA256'))
        if key[0] in ('C1', 'C2', 'C4') and key[0] in identities and identities[key[0]] != identity:
            raise ValueError('No-question prices must use the same run identity for pairing')
        identities[key[0]] = identity
        if key[0] in ('C1', 'C2', 'C4'):
            pairs = {}
            for schedule in schedules:
                for row in schedule['rows']:
                    row_key = (schedule['variant'], row['replicateId'], row['main'])
                    if row_key in pairs:
                        raise ValueError('Duplicate no-question pairing coordinate')
                    pairs[row_key] = (row['latentDisplayed'], row['logicalToDisplayed'],
                                      row['initialBudget'], row['rootSHA256'])
            if key[0] in noask_pairs and noask_pairs[key[0]] != pairs:
                raise ValueError('No-question prices differ in paired roots or needs')
            noask_pairs[key[0]] = pairs
        provenance.append({'condition': key[0], 'price': key[1], 'randomization': value['randomization'],
                           'runtime': value['runtime'], 'sourceSHA256': value['sourceSHA256'],
                           'preparedBindingSHA256': value.get('preparedBindingSHA256'),
                           'lookupSHA256': value.get('lookupSHA256'), 'latentSHA256': value.get('latentSHA256'),
                           'scope': value['scope'], 'authority': 'caller-supplied fragment; not independently authenticated'})
        cells[key] = {'condition': key[0], 'price': key[1], 'epoch': value['epoch'], 'schedules': schedules}
    if set(cells) != expected_noask:
        raise ValueError('Missing no-question fragments')
    paid_seen, paid_bindings = set(), {}
    for value in paid:
        if value.get('schema') != 'fresh-paid-fold-schedule-v1' or value.get('historicalEquivalence') is not False:
            raise ValueError('Invalid paid schedule fragment')
        condition, variant, binding = value['condition'], value['variant'], value['binding']
        if condition not in ('C3', 'C5') or type(variant) is not int or not 0 <= variant < 9 or (condition, variant) in paid_seen:
            raise ValueError('Duplicate or foreign paid schedule')
        identity = {k: binding[k] for k in ('condition', 'runId', 'seed', 'preparedBindingSHA256', 'sourceSHA256', 'runtime')}
        if identity['condition'] != condition or (condition in paid_bindings and paid_bindings[condition] != identity):
            raise ValueError('Mixed paid run/source/runtime identity')
        paid_bindings[condition] = identity
        paid_seen.add((condition, variant))
        observed, paired_rows = set(), None
        for fragment in value['fragments']:
            key = (condition, fragment['price'])
            if (fragment['condition'] != condition or fragment['variant'] != variant or key in expected_noask or
                    key[1] not in fresh_folded_gap.PRICES or key in observed):
                raise ValueError('Invalid paid price fragment')
            observed.add(key)
            epoch = fragment['epoch']
            current = {}
            for row in fragment['rows']:
                row_key = (row['replicateId'], row['main'])
                if row_key in current:
                    raise ValueError('Duplicate paid pairing coordinate')
                current[row_key] = (row['latentDisplayed'], row['logicalToDisplayed'], row['initialBudget'],
                                    row['rootScientificSHA256'], row['groupBindingSHA256'])
            if paired_rows is not None and paired_rows != current:
                raise ValueError('Paid prices differ in latent pair or source binding')
            paired_rows = current
            if key not in cells:
                cells[key] = {'condition': condition, 'price': key[1], 'epoch': epoch, 'schedules': []}
            if cells[key]['epoch'] != epoch:
                raise ValueError('Mixed paid epochs')
            cells[key]['schedules'].append({'variant': variant, 'block': 0,
                                            'replicates': fragment['replicateIds'], 'rows': fragment['rows']})
        expected_prices = {(condition, price) for price in fresh_folded_gap.PRICES if price != fresh_folded_gap.PRICE}
        if observed != expected_prices:
            raise ValueError('Incomplete paid price group')
        provenance.append({'condition': condition, 'variant': variant, 'binding': binding,
                           'scope': value['scope'], 'authority': 'caller-supplied schedule; not independently authenticated'})
    if paid_seen != {(condition, variant) for condition in ('C3', 'C5') for variant in range(9)}:
        raise ValueError('Missing paid schedules')
    expected = {(f'C{i}', price) for i in range(1, 6) for price in fresh_folded_gap.PRICES}
    if set(cells) != expected or any(len(v['schedules']) != 9 for v in cells.values()):
        raise ValueError('Incomplete 30-cell output')
    for key, cell in cells.items():
        for schedule in cell['schedules']:
            variant, reps, rows = schedule['variant'], schedule['replicates'], schedule['rows']
            if any((r['condition'], r['price'], r['epoch']) != (*key, cell['epoch']) for r in rows):
                raise ValueError('Row identity differs from cell')
            a = figure4_folds.compute_fold(rows, variant, 0, key[1], replicates=reps)
            b = figure4_folds_reference.read_fold(rows, variant=variant, block=0, price=key[1], replicates=reps)
            if (a['slope'] != b['slope'] or a['nBeforeTies'] != b['beforeTies'] or
                    a['nAfterTies'] != b['nonTies'] or a['tieIDs'] != b['ties'] or a['rank'] != b['rank'] or
                    a['reason'] != b['reason'] or a['defined'] != (b['status'] == 'defined')):
                raise ValueError('Independent assembled fold checks differ')
    return {'schema': 'figure4-trial-rows-v1', 'cells': [cells[key] for key in sorted(cells)],
            'scope': 'fresh mixed-member endpoints, not authenticated historical trajectories',
            'provenance': provenance, 'historicalEquivalence': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fragment', nargs=2, action='append', metavar=('PATH', 'SHA256'), required=True)
    p.add_argument('--paid-schedule', nargs=2, action='append', metavar=('PATH', 'SHA256'), required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = assemble([load(*item) for item in args.fragment], [load(*item) for item in args.paid_schedule])
    result['fragmentSHA256'] = [item[1] for item in args.fragment]
    result['paidScheduleSHA256'] = [item[1] for item in args.paid_schedule]
    io._require_ignored(args.output, ROOT)
    digest = io.write_once(args.output, result)
    print(json.dumps({'status': 'assembled', 'inputSHA256': digest, 'historicalEquivalence': False}))


if __name__ == '__main__':
    main()
