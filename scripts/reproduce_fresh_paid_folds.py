#!/usr/bin/env python3
"""Generate one resumable fresh paid-search schedule for C3 or C5."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.design_validation import (c5_public_reproduction as io, fresh_paid_folds,
                                   fresh_paid_trajectory, personal_time_inputs,
                                   personal_time_sensitivity)
from src.design_validation.bounded_task import normalize_log_weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--condition', choices=('C3', 'C5'), required=True)
    p.add_argument('--variant', type=int, choices=range(9), required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--roots-directory', type=Path, required=True)
    p.add_argument('--roots-scope', choices=('full', 'condition'), default='full')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    io._require_ignored(args.output, ROOT)
    context = personal_time_sensitivity.load_context(ROOT / 'configs/personal_time_sensitivity.json')
    selected = (personal_time_inputs.select_roots(full=True) if args.roots_scope == 'full' else
                personal_time_inputs.selection([{'conditionId': args.condition, 'scheduleVariant': v, 'mainIndex': m}
                                                for v in range(9) for m in range(1, 11)]))
    roots, prepared_binding, _ = personal_time_sensitivity.load_roots(context, selected, args.roots_directory)
    roots = [r for r in roots if r['conditionId'] == args.condition and r['scheduleVariant'] == args.variant]
    if len(roots) != 10:
        raise ValueError('Exactly ten prepared roots for this schedule required')
    source_paths = [Path(__file__), *sorted((ROOT / 'src').rglob('*.py'))]
    source_hashes = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in source_paths}
    binding = {'condition': args.condition, 'variant': args.variant, 'runId': args.run_id, 'seed': args.seed,
               'preparedBindingSHA256': personal_time_inputs.digest(prepared_binding),
               'sourceSHA256': source_hashes, 'runtime': personal_time_sensitivity.runtime_identity(),
               'python': platform.python_version(), 'numpy': np.__version__, 'historicalEquivalence': False}
    groups = []
    for root in roots:
        main = root['mainIndex']
        coordinate = {'conditionId': args.condition, 'scheduleVariant': args.variant, 'mainIndex': main}
        prepared = {'schema': 'personal-time-original-roots-v1', 'selection': [coordinate],
                    'nodeVersion': '22.14.0', 'realizedPolicyHistoriesGenerated': False, 'roots': [root]}
        laws = {logical: normalize_log_weights(np.asarray(root['initialLogs'][slot], dtype=float)).tolist()
                for slot, logical in enumerate(root['logicalToDisplayed'])}
        for rep in range(1, 11):
            coords = {'condition': args.condition, 'variant': args.variant, 'main': main, 'replicate': rep,
                      'seed': args.seed, 'populationId': context['recipe']['populationId']}
            own = {'schedule': binding, 'rootSHA256': personal_time_inputs.digest(root), 'coordinates': coords}
            path = args.output / 'checkpoints' / ('m%02d_r%02d.json' % (main, rep))
            if path.exists():
                saved = json.loads(path.read_bytes())
                if (saved.get('binding') != own or saved.get('groupSHA256') !=
                        hashlib.sha256(io.canonical_bytes(saved.get('group'))).hexdigest()):
                    raise ValueError('Existing paid checkpoint identity or bytes differ')
                group = saved['group']
            else:
                group = fresh_paid_trajectory.run_group(prepared, ROOT / 'configs/personal_time_sensitivity.json',
                                                        coords, args.run_id, laws)
                io.write_once(path, {'binding': own, 'group': group,
                                     'groupSHA256': hashlib.sha256(io.canonical_bytes(group)).hexdigest()})
            groups.append(group)
    result = fresh_paid_folds.reduce_schedule(args.condition, args.variant, list(range(1, 11)), groups)
    result['binding'] = binding
    target = args.output / 'schedule.json'
    if target.exists():
        if json.loads(target.read_bytes()) != result:
            raise ValueError('Existing paid schedule differs')
    else:
        io.write_once(target, result)
    print(json.dumps({'status': 'complete', 'condition': args.condition, 'variant': args.variant,
                      'historicalEquivalence': False}, sort_keys=True))


if __name__ == '__main__':
    main()
