"""Plot checked conditional price regions from a locally generated reduction."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from src.design_validation.c5_public_reproduction import _require_ignored
    import matplotlib.pyplot as plt
    _require_ignored(args.output, ROOT)
    data = json.loads(args.input.read_text())
    rows = data['results']
    if len(rows) != 14 or args.output.exists():
        raise ValueError('Expected 14 rows and a new output')
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, row in enumerate(rows):
        for shift, mode in ((-.13, 'joint'), (.13, 'one_second')):
            region = row['modes'][mode]['region']
            if region['state'] != 'CERTIFIED_REGION':
                continue
            a, b = float(Fraction(region['left'])), float(Fraction(region['right']))
            ax.plot([a, b], [i+shift, i+shift], lw=2, label=mode if i == 0 else None)
    ax.set_yticks(range(len(rows)), [r['setting_id'] for r in rows], fontsize=7)
    ax.set_xlabel('Price (approximate); endpoint openness is in the reduction JSON')
    ax.set_title('Caller-supplied conditional regions; source not verified by plot')
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == '__main__':
    main()
