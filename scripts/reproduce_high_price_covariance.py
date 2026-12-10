#!/usr/bin/env python3
"""Decompose C4 high-price covariance using checked fixed-action source."""
import argparse
from pathlib import Path
import sys

if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.design_validation import (c5_public_reproduction as common,
                                   high_price_population as population,
                                   high_price_population_reference as population_reader,
                                   high_price_population_inputs as scientific,
                                   high_price_covariance as producer,
                                   high_price_covariance_reference as reader)


def calculate(conditions):
    matching = [x for x in conditions if x['condition'] == 'C4']
    if len(matching) != 1 or len(matching[0]['roots']) != 90:
        raise ValueError('Exactly 90 fixed C4 roots required')
    schedules = []
    for variant in range(9):
        roots = matching[0]['roots'][variant * 10:(variant + 1) * 10]
        if [(r['variant'], r['main']) for r in roots] != [(variant, m) for m in range(1, 11)]:
            raise ValueError('Complete ordered root identities required')
        moments = []
        for root in roots:
            if type(root['firstDisplayIndex']) is not int or root['firstDisplayIndex'] not in (0, 1000):
                raise ValueError('C4 requires a fixed full-allocation action')
            a, b = population.cdf_counts(root['cdfA']), population.cdf_counts(root['cdfB'])
            if a != population_reader.strict_counts(root['cdfA']) or b != population_reader.strict_counts(root['cdfB']):
                raise ValueError('Independent finite-law partitions differ')
            fields = a, b, root['budgetMillihours'], root['firstLogical'], root['firstDisplayIndex']
            value = population.root_moments(*fields)
            if value != population_reader.root_moments(*fields):
                raise ValueError('Independent root moments differ')
            moments.append(value)
        schedule = population.schedule(moments)
        if schedule != population_reader.schedule(moments) or schedule['status'] != 'defined':
            raise ValueError('Undefined or mismatched population projection')
        schedules.append({'roots': moments, 'slope': schedule['slope']})
    result = producer.decompose_nine(schedules)
    reader.verify_nine(schedules, result)
    return {'schema': 'high-price-c4-covariance-v1', 'result': result,
            'target': 'equal ten-root mixture before non-tie conditioning; equal nine-schedule average',
            'law': 'fingerprinted ordered binary64 CDF and 53-bit strict-grid sampler',
            'interpretation': 'descriptive fixed-model population diagnostic; not causal, human, or OLS inference',
            'y1': 'true higher-need recipient receives all resources',
            'action': 'fixed lower-estimated-need action; not a rounded-display rule',
            'historicalParity': 'full upstream historical numerical parity not established; source fingerprints required'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy-directory', required=True, help='Checked source from the paper-figure workflow')
    parser.add_argument('--output', required=True, help='New result file outside tracked source')
    args = parser.parse_args()
    output = Path(args.output).absolute()
    common._require_ignored(output, ROOT)
    conditions = scientific.load(args.policy_directory,
                                 ROOT / 'configs/high_price_population_source_fingerprints.json', ROOT)
    common.write_once(output, calculate(conditions))


if __name__ == '__main__':
    main()
