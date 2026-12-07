#!/usr/bin/env python3
"""Regenerate the fixed-law high-price OLS analysis without policy evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.design_validation import (c5_public_inputs, c5_public_reproduction as common,
                                   c5_public_streams, high_price_saved_ols as producer,
                                   high_price_saved_ols_reference as reader)

LOOKUP_SHA = '68b2fd36ef99aefcadb78e1831a9167134b62731787e4588d149668699c6d1a0'
LATENT_SHA = 'ae28df66e90981b68cba0b38e7fedaa5303330fa2da875e770e6ba41e629ee5c'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replicates', default='2:1840', help='Inclusive fixed-seed range')
    parser.add_argument('--output', required=True, help='New output file outside the tracked source tree')
    parser.add_argument('--endpoints', help='Optional portable saved endpoint JSON, outside Git')
    parser.add_argument('--endpoints-sha256', help='SHA256 of the supplied endpoint bytes')
    args = parser.parse_args()
    start, end = map(int, args.replicates.split(':'))
    if not 2 <= start <= end <= 1840:
        parser.error('Expected an inclusive range within 2:1840')
    lookup = ROOT / 'configs/c5_fixed_initial_policy.json'
    latent_path = ROOT / 'configs/canonical_c5_latent.json'
    raw = latent_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LATENT_SHA:
        raise ValueError('Fixed latent configuration bytes differ')
    roots = c5_public_inputs.load_fixed_inputs(lookup, LOOKUP_SHA)['roots']
    latent = c5_public_streams.ValidatedLatentConfig(json.loads(raw))
    saved = None
    if args.endpoints or args.endpoints_sha256:
        if not args.endpoints or not args.endpoints_sha256:
            parser.error('Both --endpoints and --endpoints-sha256 are required')
        raw_endpoints = Path(args.endpoints).read_bytes()
        if hashlib.sha256(raw_endpoints).hexdigest() != args.endpoints_sha256:
            raise ValueError('Supplied endpoint bytes differ')
        saved = json.loads(raw_endpoints)
        if type(saved) is not list or len(saved) != (end-start+1)*90:
            raise ValueError('Full supplied endpoint roster required')
    fits = []
    offset = 0
    for rep in range(start, end + 1):
        for variant in range(9):
            if saved is None:
                points = producer.fixed_seed_points(roots, latent, rep, variant)
            else:
                points = producer.saved_points(saved[offset:offset+10], roots, rep, variant)
                if points != reader.saved_points(saved[offset:offset+10], roots, rep, variant):
                    raise ValueError('Independent endpoint admission differs')
                offset += 10
            first = producer.fit(rep, variant, points)
            second = reader.fit(rep, variant, points)
            if first != second:
                raise ValueError('Independent schedule fit differs')
            fits.append(first)
    summary = producer.summarize(fits, list(range(start, end + 1)))
    reader.check_summary(fits, summary, list(range(start, end + 1)))
    summary['identity'] = ('fixed-seed-regeneration-not-historically-authenticated' if saved is None
                           else 'caller-supplied-endpoints-not-historically-authenticated')
    summary['endpointSHA256'] = args.endpoints_sha256 if saved is not None else None
    summary['historicalEquivalence'] = False
    summary['statisticalAuthorization'] = False
    summary['lookupSHA256'] = LOOKUP_SHA
    summary['latentSHA256'] = LATENT_SHA
    summary['cdfBound'] = {'epsilon': ['1', '20'], 'family': ['M', 'S'],
                           'interpretation': 'simultaneous vertical CDF error, not a slope interval',
                           'premises': 'iid complete repetitions and non-adaptive two-CDF family selection',
                           'applicability': 'conditional_only', 'preregistered': False} if (start, end) == (2, 1840) else None
    output = Path(args.output).absolute()
    common._require_ignored(output, ROOT)
    common.write_once(output, summary)


if __name__ == '__main__':
    main()
