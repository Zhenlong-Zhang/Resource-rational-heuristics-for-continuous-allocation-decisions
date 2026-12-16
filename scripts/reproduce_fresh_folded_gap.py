#!/usr/bin/env python3
"""Generate the supported fresh first-displayed C5 folded-gap fragment."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.design_validation import (c5_public_inputs, c5_public_reproduction,
                                   c5_public_streams, fresh_folded_gap,
                                   personal_time_inputs, personal_time_sensitivity)

LOOKUP_SHA = '68b2fd36ef99aefcadb78e1831a9167134b62731787e4588d149668699c6d1a0'
LATENT_SHA = 'ae28df66e90981b68cba0b38e7fedaa5303330fa2da875e770e6ba1e629ee5c'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', required=True)
    parser.add_argument('--price', required=True)
    parser.add_argument('--start', type=int, default=2, help='First of ten consecutive repetitions')
    parser.add_argument('--run-id', required=True, help='Distinct portable fresh-run identifier')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--roots-directory', type=Path, help='Prepared public sensitivity input directory')
    parser.add_argument('--roots-scope', choices=('full', 'condition'), default='full')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if (args.condition not in ('C1', 'C2', 'C3', 'C4', 'C5') or args.price not in fresh_folded_gap.PRICES or
            (args.condition in ('C3', 'C5') and args.price != fresh_folded_gap.PRICE)):
        parser.error('This fresh condition-price member is not implemented')
    if args.condition == 'C5':
        latent_bytes = (ROOT / 'configs/canonical_c5_latent.json').read_bytes()
        if hashlib.sha256(latent_bytes).hexdigest() != LATENT_SHA:
            raise ValueError('Fixed latent configuration bytes differ')
        roots = c5_public_inputs.load_fixed_inputs(ROOT / 'configs/c5_fixed_initial_policy.json', LOOKUP_SHA)['roots']
        latent = c5_public_streams.ValidatedLatentConfig(json.loads(latent_bytes))
        result = fresh_folded_gap.generate_first_display(roots, latent, args.start, args.run_id, args.seed)
        result['lookupSHA256'], result['latentSHA256'] = LOOKUP_SHA, LATENT_SHA
    else:
        if args.roots_directory is None:
            parser.error('C1-C4 requires a separately prepared public roots directory')
        context = personal_time_sensitivity.load_context(ROOT / 'configs/personal_time_sensitivity.json')
        selected = (personal_time_inputs.select_roots(full=True) if args.roots_scope == 'full' else
                    personal_time_inputs.selection([{'conditionId': args.condition, 'scheduleVariant': v, 'mainIndex': m}
                                                    for v in range(9) for m in range(1, 11)]))
        roots, binding, _ = personal_time_sensitivity.load_roots(context, selected, args.roots_directory)
        roots = [r for r in roots if r['conditionId'] == args.condition]
        fixed_equal = args.condition in ('C1', 'C3') and args.price == fresh_folded_gap.PRICE
        proof = None if fixed_equal else fresh_folded_gap.derive_noask_actions(context, roots, args.price)
        actions = [record['index'] for record in proof['records']] if proof is not None else None
        result = fresh_folded_gap.generate_fixed_equal(roots, args.condition, args.start, args.run_id, args.seed,
                                                        price=args.price, actions=actions)
        if proof is not None:
            result['initialStopCheck'] = proof
            result['scope'] = 'current-source producer/reference initial-stop check; not historical replay'
        result['preparedBindingSHA256'] = personal_time_inputs.digest(binding)
    source_paths = [Path(__file__), *sorted((ROOT / 'src').rglob('*.py'))]
    result['sourceSHA256'] = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in source_paths}
    c5_public_reproduction._require_ignored(args.output, ROOT)
    c5_public_reproduction.write_once(args.output, result)
    print(json.dumps({'status': 'generated', 'scope': result['scope'],
                      'historicalEquivalence': False}, sort_keys=True))


if __name__ == '__main__':
    main()
