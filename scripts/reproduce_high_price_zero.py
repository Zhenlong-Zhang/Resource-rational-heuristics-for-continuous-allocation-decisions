#!/usr/bin/env python3
"""Check fresh C1/C3 no-question half-share population projections."""
import argparse
from pathlib import Path
import sys

if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.design_validation import c5_public_reproduction as common, high_price_zero_fresh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy-directory', required=True, help='Checked public C1/C3 policy outputs')
    parser.add_argument('--output', required=True, help='New result file outside tracked source')
    args = parser.parse_args()
    output = Path(args.output).absolute()
    common._require_ignored(output, ROOT)
    roots, binding = high_price_zero_fresh.load_checked_source(ROOT / 'configs/personal_time_sensitivity.json',
                                                                args.policy_directory)
    result = high_price_zero_fresh.calculate(roots, source_identity='checked public source; fresh runtime')
    result['checkedPublicSourceBinding'] = binding
    common.write_once(output, result)


if __name__ == '__main__':
    main()
