"""Fresh, source-bound fixed-root C2/C3 prior perturbations."""
import copy
import json
from pathlib import Path
import struct
import subprocess

from .strategy_cards import inputs

EXPECTED = {
    'C2-gap': {'condition': 'C2', 'centres': [40, 80], 'spreads': [2, 2]},
    'C3-gap': {'condition': 'C3', 'centres': [45, 75], 'spreads': [18, 18]},
    'C3-wide': {'condition': 'C3', 'centres': [50, 70], 'spreads': [24, 24]},
    'C3-both': {'condition': 'C3', 'centres': [45, 75], 'spreads': [24, 24]},
}


def tasks(roots, variant, spec):
    """Change only the intended prior parameters and instrument cap."""
    if variant not in EXPECTED or spec != EXPECTED[variant]:
        raise ValueError('Changed fixed perturbation definition')
    out = []
    for old in roots:
        if old['id'][0] != spec['condition']:
            continue
        task = copy.deepcopy(old['task'])
        scale, gap = task['scale'], task['gap_offset']
        if scale not in (0.95, 1.0, 1.05) or gap not in ((-5, 0, 5) if spec['condition'] == 'C2' else (0,)):
            raise ValueError('Unexpected original schedule')
        order = old['orderedPhysical']
        if order not in (['A', 'B'], ['B', 'A']):
            raise ValueError('Unexpected displayed order')
        logical = [(spec['centres'][0] + gap) * scale, (spec['centres'][1] - gap) * scale]
        task['prior_centres'] = [logical[('A', 'B').index(side)] for side in order]
        task['prior_spreads'] = [spec['spreads'][('A', 'B').index(side)] * scale for side in order]
        task['max_assessments'] = 20
        if task['total_millihours'] <= 5 * task['cost_millihours'] or task['cost_millihours'] <= 0:
            raise ValueError('Infeasible budget or fee')
        out.append({'id': list(old['id']), 'task': task, 'orderedPhysical': list(order),
                    'orderProof': copy.deepcopy(old['orderProof']),
                    'baselineRootSHA256': inputs.digest(old), 'variant': variant})
    if len(out) != 90 or len({tuple(x['id']) for x in out}) != 90:
        raise ValueError('Exactly 90 original roots per perturbation required')
    return out


def generate(roots, variant, spec, node):
    generated = tasks(roots, variant, spec)
    request = [{'id': x['id'], 'centres': x['task']['prior_centres'],
                'spreads': x['task']['prior_spreads']} for x in generated]
    helper = Path(__file__).with_name('perturbed_tutoring_source.cjs')
    process = subprocess.run([node, str(helper)], input=json.dumps(request), text=True,
                             capture_output=True, check=True)
    data = json.loads(process.stdout)
    if len(data) != len(generated):
        raise ValueError('Incomplete native prior roster')
    for root, value in zip(generated, data):
        if value['id'] != root['id'] or len(value['logs']) != 2 or any(len(x) != 100 for x in value['logs']):
            raise ValueError('Invalid native prior identity')
        root['logsHex'] = [[float(x).hex() for x in row] for row in value['logs']]
        root['logBits'] = [[struct.pack('>d', float(x)).hex() for x in row] for row in value['logs']]
    return inputs.render(generated, node)
