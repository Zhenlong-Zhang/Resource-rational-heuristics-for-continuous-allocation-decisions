#!/usr/bin/env python3
"""Reproduce fixed-action high-price population projections from checked source."""
import argparse
from fractions import Fraction
from pathlib import Path
import sys

if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.design_validation import (c5_public_reproduction as common, high_price_population as producer,
                                   high_price_population_reference as reader, high_price_population_inputs as scientific)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy-directory', required=True, help='Checked policy output from the paper-figure workflow')
    parser.add_argument('--output', required=True, help='New result file outside tracked source')
    args = parser.parse_args()
    output = Path(args.output).absolute()
    common._require_ignored(output, ROOT)
    inputs = scientific.load(args.policy_directory,
                             ROOT / 'configs/high_price_population_source_fingerprints.json', ROOT)
    conditions = []
    for condition in inputs:
        schedules = []
        for variant in range(9):
            roots = condition['roots'][10*variant:10*(variant+1)]
            if [r['main'] for r in roots] != list(range(1, 11)):
                raise ValueError('Complete original schedule required')
            moments = []
            for root in roots:
                a, b = producer.cdf_counts(root['cdfA']), producer.cdf_counts(root['cdfB'])
                if a != reader.strict_counts(root['cdfA']) or b != reader.strict_counts(root['cdfB']):
                    raise ValueError('Independent strict-CDF partitions differ')
                fields = (a, b, root['budgetMillihours'], root['firstLogical'], root['firstDisplayIndex'])
                value = producer.root_moments(*fields)
                if value != reader.root_moments(*fields):
                    raise ValueError('Independent root moments differ')
                moments.append(value)
            calculated = producer.schedule(moments)
            if calculated != reader.schedule(moments):
                raise ValueError('Independent schedule projection differs')
            schedules.append({'variant': variant, **calculated})
        unavailable = [x['variant'] for x in schedules if x['status'] != 'defined']
        mean = None if unavailable else sum((producer.rational(x['slope']) for x in schedules), Fraction()) / 9
        conditions.append({'condition': condition['condition'], 'schedules': schedules,
                           'status': 'unavailable' if unavailable else 'defined',
                           'undefinedSchedules': unavailable,
                           'meanSlope': None if mean is None else producer.pair(mean)})
    common.write_once(output, {'schema': 'high-price-fixed-action-population-v1',
        'conditions': conditions, 'price': ['1', '100'], 'exact': True,
        'target': 'equally mix ten roots before non-tie conditioning, then average nine schedule slopes',
        'law': 'fingerprinted historical R12 ordered binary64 CDF and 53-bit strict-grid sampler',
        'assumptions': ['fixed received no-question actions', 'independent latent recipients within each root'],
        'interpretation': 'conditional population projection, not ten-point OLS or its SD',
        'monteCarloInterval': None})


if __name__ == '__main__':
    main()
