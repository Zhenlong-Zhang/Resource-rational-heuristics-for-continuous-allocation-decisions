"""Recompute conditional price certificates from an externally supplied scientific bundle."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    from src.design_validation import conditional_control, conditional_control_reference
    from src.design_validation.c5_public_reproduction import _require_ignored
    from src.design_validation.strategy_cards.inputs import write
    _require_ignored(args.output, ROOT)
    raw = args.input.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.sha256:
        raise ValueError('Input bytes do not match expected hash')
    doc = json.loads(raw)
    rows = doc['controlGridRows']
    if len(rows) != 14 or len({r['setting_id'] for r in rows}) != 14:
        raise ValueError('Complete distinct 14-setting roster required')
    results = []
    ranking = []
    for row in rows:
        modes = {}
        for mode in ('joint', 'one_second'):
            control = row['modes'][mode]['control']
            calculated = conditional_control.calculate(control['constraints'], mode)
            conditional_control_reference.check(control['constraints'], mode, calculated)
            if calculated['region'] != control['certifiedRegion'] or calculated['windowLower'] != control['globalMargin']['lower']:
                raise ValueError('Supplied control summary mismatch')
            calculated['windowStatus'] = 'STRICT_CERTIFIED' if Fraction(calculated['windowLower']) > 0 else 'UNKNOWN'
            modes[mode] = calculated
        results.append({'setting_id': row['setting_id'], 'modes': modes})
        control = row['modes']['joint']['control']
        region = modes['joint']['region']
        anchor = Fraction(1, 10000)
        if region['state'] == 'CERTIFIED_REGION':
            left, right = Fraction(region['left']), Fraction(region['right'])
            anchored = (left < anchor or left == anchor and region['leftClosed']) and (anchor < right or anchor == right and region['rightClosed'])
            reach_better = right > Fraction(control['baselineReachRight']) or (right == Fraction(control['baselineReachRight']) and region['rightClosed'] and control['baselineReachOpen'])
            margin_better = Fraction(modes['joint']['windowLower']) > Fraction(control['baselineGlobalMarginLower'])
            if anchored and reach_better and margin_better and Fraction(modes['joint']['windowLower']) > 0:
                edges = control['constraints']
                primary = min(Fraction(e['gpaLower']) - p*Fraction(e['timeUpper']) for e in edges for p in (anchor, Fraction(1,1000)))
                at_anchor = min(Fraction(e['gpaLower']) - anchor*Fraction(e['timeUpper']) for e in edges)
                ranking.append((row['setting_id'], right, region['rightClosed'], Fraction(modes['joint']['windowLower']), at_anchor, primary))
    primary = [x for x in ranking if x[5] > 0]
    eligible = primary or ranking
    key = (lambda x: (x[5],)) if primary else (lambda x: (x[1], x[2], x[3], x[4]))
    best = max((key(x) for x in eligible), default=None)
    leaders = sorted(x[0] for x in eligible if key(x) == best) if best is not None else []
    conditional_control_reference.check_leaders(rows, leaders)
    write(args.output, {'results': results, 'inputSHA256': args.sha256,
                        'conditionalCoLeaders': leaders,
                        'scope': 'conditional arithmetic only; supplied source authenticity, scientific identities, units and costs require separate verification'})
    print(json.dumps({'status': 'CONDITIONAL_ARITHMETIC_CHECKED_SOURCE_UNVERIFIED', 'settings': len(results)}))


if __name__ == '__main__':
    main()
