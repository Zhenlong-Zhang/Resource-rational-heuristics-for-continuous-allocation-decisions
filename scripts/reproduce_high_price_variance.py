#!/usr/bin/env python3
"""Decompose the dispersion of previously computed nine-schedule OLS fits."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.design_validation import (c5_public_reproduction as common,
                                   high_price_variance as producer,
                                   high_price_variance_reference as reader)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits', required=True, help='Saved summary containing the complete fit roster')
    parser.add_argument('--fits-sha256', required=True, help='Expected SHA-256 of supplied bytes')
    parser.add_argument('--replicates', default='2:1840', help='Inclusive contiguous replicate range')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    start, end = map(int, args.replicates.split(':'))
    if not 2 <= start < end <= 1840:
        parser.error('Expected at least two contiguous replicates within 2:1840')
    raw = Path(args.fits).read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.fits_sha256:
        raise ValueError('Supplied fit bytes do not match their hash')
    data = json.loads(raw)
    fits = data['fits']
    ids = range(start, end + 1)
    result = producer.calculate(fits, ids)
    reader.verify(fits, result, ids)
    output = Path(args.output).absolute()
    common._require_ignored(output, ROOT)
    common.write_once(output, {'schema': 'high-price-ols-variance-v1', 'inputSHA256': args.fits_sha256,
        'inputIdentityClaim': data.get('identity', 'caller-supplied'), 'inputIdentityAuthenticated': False, 'result': result,
        'interpretation': 'saved-fit descriptive decomposition; arithmetic intervals are not confidence intervals',
        'assumptions': 'iid nine-vectors conditional on all fits defined for iid component interpretation',
        'historicalParity': 'not established by input hash or fresh fixed-seed generation'})


if __name__ == '__main__':
    main()
