"""Plot trusted, independently rechecked conditional optimization cases."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--symbolic-seconds', choices=('1/2', '1', '2'), required=True)
    p.add_argument('--c2-gap', type=int, choices=(30, 40, 50, 60, 70), default=30)
    p.add_argument('--c3-spread', type=int, choices=(12, 18, 24, 30, 36), default=18)
    p.add_argument('--c3-gap', type=int, choices=(10, 20, 30, 40, 50, 60), default=20)
    p.add_argument('--trust-local-generated', action='store_true', required=True)
    args = p.parse_args()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.design_validation import optimization_screen_reference
    from src.design_validation.c5_public_reproduction import _require_ignored
    _require_ignored(args.output, ROOT)
    duration = str(F(args.symbolic_seconds))
    label = {'1/2': 'half', '1': 'one', '2': 'two'}[duration]
    cache = {}
    def case(c2, c3):
        key = c2, c3
        if key not in cache:
            path = args.cases / (c2 + '__' + c3 + '__' + label + '.json')
            if not path.is_file():
                cache[key] = None
            else:
                value = json.loads(path.read_text())
                if (value.get('schema') != 'optimization-grid-case-v1' or value.get('c2') != c2 or
                        value.get('c3') != c3 or value.get('symbolicSeconds') != duration):
                    raise ValueError('Case identity differs')
                if value.get('status') == 'UNKNOWN':
                    cache[key] = None
                elif value.get('status') == 'CHECKED_CONDITIONAL':
                    optimization_screen_reference.verify(value['screenInputRows'], value['result'])
                    cache[key] = value
                else:
                    raise ValueError('Invalid case status')
        return cache[key]
    def margin(c2, c3):
        value = case(c2, c3)
        return np.nan if value is None else float(max(F(x['limitingAt0001']['lowerMargin'])
                                                       for x in value['result']['assignmentAudit']))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    destinations = [output / (name + '.pdf') for name in ('gap_grid', 'spread_grid', 'price_map')]
    if any(x.exists() for x in destinations):
        raise ValueError('Refusing to overwrite existing plots')
    gaps2, gaps3, spreads = (30, 40, 50, 60, 70), (10, 20, 30, 40, 50, 60), (12, 18, 24, 30, 36)
    grids = [([[margin('C2-d%d' % a, 'C3-d%d-s%d' % (b, args.c3_spread)) for a in gaps2] for b in gaps3],
              gaps2, gaps3, 'C2 centre gap', 'C3 centre gap'),
             ([[margin('C2-d%d' % args.c2_gap, 'C3-d%d-s%d' % (a, b)) for a in gaps3] for b in spreads],
              gaps3, spreads, 'C3 centre gap', 'C3 kernel spread')]
    selected = case('C2-d%d' % args.c2_gap, 'C3-d%d-s%d' % (args.c3_gap, args.c3_spread))
    if selected is None:
        raise ValueError('Selected price-map case is missing or unresolved')
    for path, (matrix, xs, ys, xlabel, ylabel) in zip(destinations[:2], grids):
        fig, ax = plt.subplots(figsize=(7, 5))
        colors = plt.get_cmap('viridis').copy()
        colors.set_bad('lightgrey')
        image = ax.imshow(np.ma.masked_invalid(np.array(matrix, dtype=float)), origin='lower', aspect='auto', cmap=colors)
        ax.set_xticks(range(len(xs)), xs); ax.set_yticks(range(len(ys)), ys)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.set_title('Best lower margin at exact 0.0001; shared duration ' + duration + ' s')
        fig.colorbar(image, ax=ax, label='Lower margin (combined GPA)')
        fig.text(.5, .01, 'Grey: missing/unknown. Nonpositive: no certificate, not proof of impossibility.\n'
                 'Conditional trusted cases; illustrative cost, not measured human time.', ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(path); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 9))
    labels = []
    for condition in ('C1', 'C2', 'C3', 'C4', 'C5'):
        for card in ('E', 'G', 'Q', 'L', 'F', 'H'):
            labels.append(condition + ' ' + card)
            span = selected['result']['menu']['conditions'][condition][card]['sufficientPriceRegion']
            if span is not None:
                lo, hi = float(F(span['lower'])), float(F(span['upper']))
                ax.plot([lo, hi], [len(labels)-1]*2, linewidth=3)
                ax.scatter([lo, hi], [len(labels)-1]*2,
                           facecolors=['none' if span['lowerOpen'] else 'black',
                                       'none' if span['upperOpen'] else 'black'], edgecolors='black', s=22)
    ax.set_yticks(range(len(labels)), labels); ax.set_xlabel('Combined GPA per personal second')
    ax.set_title('Individual strict-winner regions; shared duration ' + duration + ' s')
    fig.text(.5, .01, 'Blank: not certified, not impossible. Open/filled dots: open/closed endpoints.\n'
             'Coordinates are approximate; exact fractions are in case data. Not joint assignments or human time.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig(destinations[2]); plt.close(fig)
    return {'status': 'PLOTTED_CONDITIONAL', 'files': len(destinations),
            'scope': 'caller-trusted source cases; missing cases are not zero'}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True))
