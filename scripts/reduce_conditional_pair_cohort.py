"""Check and rank a complete, externally supplied conditional C2/C3 pair cohort."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Supplied content hash differs')
    return json.loads(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'roster', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    for name in ('input-sha256', 'roster-sha256'):
        p.add_argument('--'+name, required=True)
    args = p.parse_args()
    from src.design_validation import conditional_pair_cohort, conditional_pair_cohort_reference, conditional_control_reference
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards.inputs import write
    _require_ignored(args.output, ROOT)
    bundle = read(args.input, args.input_sha256)
    roster = read(args.roster, args.roster_sha256)
    result = conditional_pair_cohort.evaluate(bundle['rows'], roster['setting_ids'])
    conditional_pair_cohort_reference.verify(bundle['rows'], roster['setting_ids'], result)
    for row, checked in zip(bundle['rows'], result['rows']):
        for mode in ('joint', 'one_second'):
            value = checked['modes'][mode]
            if value['state'] == 'CHECKED':
                conditional_control_reference.check(row['modes'][mode]['constraints'], mode,
                    {'region':value['region'], 'windowLower':value['windowLower']})
    result['inputSHA256'] = args.input_sha256
    result['rosterSHA256'] = args.roster_sha256
    write(args.output, result)
    print(json.dumps({'status':'CONDITIONAL_CHECKED_SOURCE_UNVERIFIED', 'rows':len(result['rows']),
                      'representative':result['representative']}))


if __name__ == '__main__':
    main()
