"""Build finite ideal repeated-report factors from authenticated public roots."""
from fractions import Fraction as F
import json
from pathlib import Path
import subprocess
from . import f3_sides, f3_sides_reference
from .strategy_cards import external_bounds, external_reference


def _integer_pair(pair, scale):
    values = [x * scale for x in pair]
    if any(v.denominator != 1 for v in values):
        raise ValueError('Expected exact dyadic law endpoints')
    return tuple(int(v) for v in values)


def sides(root, order, first, node):
    if order not in (0, 1) or type(first) is not int or not 1 <= first <= 100:
        raise ValueError('F3 order/first report')
    task = root['task']
    if task['max_assessments'] < 3 or task['total_millihours'] <= 3 * task['cost_millihours']:
        raise ValueError('Three successful requests and positive remaining budget required')
    priors = [external_bounds.prior(tuple(row)) for row in root['logsHex']]
    channel = external_bounds.channel(F(task['report_width']))
    for prior, logs in zip(priors, root['logsHex']):
        for outer, inner in zip(prior, external_reference.root_law(tuple(logs))):
            if not outer[0] <= inner[0] <= inner[1] <= outer[1]:
                raise ValueError('Independent prior law not enclosed')
    reference_channel = external_reference.channel(F(task['report_width']))
    for row, reference in zip(channel, reference_channel):
        for outer, inner in zip(row, reference):
            if not outer[0] <= inner[0] <= inner[1] <= outer[1]:
                raise ValueError('Independent channel law not enclosed')
    scale = 1 << 160
    channel_int = {n+1: {y+1: _integer_pair(pair, scale) for y, pair in enumerate(row)}
                   for n, row in enumerate(channel)}
    result = []
    for slot in (0, 1):
        count = 2 if slot == order else 1
        request = {'slot': slot, 'count': count, 'first': first if count == 2 else None,
                   'logBits': root['logBits'], 'width': task['report_width']}
        helper = Path(__file__).with_name('f3_displays.cjs')
        process = subprocess.run([node, str(helper)], input=json.dumps(request), text=True,
                                 capture_output=True, check=True)
        display = json.loads(process.stdout)
        reader = subprocess.run([node, str(helper.with_name('f3_displays_reference.cjs'))],
                                input=json.dumps(request), text=True, capture_output=True, check=True)
        if json.loads(reader.stdout) != display:
            raise ValueError('Independent local display wrapper differs')
        if len(display) != 100 or len({tuple(x['history']) for x in display}) != 100:
            raise ValueError('Incomplete native display roster')
        table = {tuple(x['history']): x['display'] for x in display}
        render = lambda history: table[tuple(history)]
        prior = {n+1: _integer_pair(pair, scale) for n, pair in enumerate(priors[slot])}
        selected = first if count == 2 else None
        p = f3_sides.side(prior, channel_int, range(1, 101), count, render, first=selected)
        r = f3_sides_reference.reconstruct(prior, channel_int, range(1, 101), count, render, first=selected)
        f3_sides_reference.check(p, r)
        result.append(p)
    return (result[order], result[1-order])
