"""Build fresh parameter-grid roots from authenticated original card roots."""
import copy
import json
from pathlib import Path
import struct
import subprocess
from .strategy_cards import inputs


def specifications(recipe):
    expected = {'schema': 'finite-tutoring-optimization-grid-v1',
                'c2_gaps': [30, 40, 50, 60, 70], 'c2_spread': 2,
                'c3_gaps': [10, 20, 30, 40, 50, 60], 'c3_spreads': [12, 18, 24, 30, 36],
                'centre': 60, 'assessment_cap': 20, 'price_units': 'combined GPA per personal second',
                'engineering_bands': [['1/10000', '1/1000'], ['1/2000', '1/500']],
                'stress_band': ['0', '1/100'], 'symbolic_seconds': ['1/2', '1', '2'],
                'scope': 'fixed-design screen; no measured human time or independent holdout'}
    if recipe != expected:
        raise ValueError('Changed frozen optimization specification')
    out = {}
    for gap in recipe['c2_gaps']:
        out['C2-d%d' % gap] = {'condition': 'C2', 'centres': [60-gap/2, 60+gap/2], 'spreads': [2, 2]}
    for gap in recipe['c3_gaps']:
        for spread in recipe['c3_spreads']:
            out['C3-d%d-s%d' % (gap, spread)] = {'condition': 'C3',
                'centres': [60-gap/2, 60+gap/2], 'spreads': [spread, spread]}
    return out


def generate(roots, name, recipe, node):
    specs = specifications(recipe)
    if name not in specs:
        raise ValueError('Unknown grid setting')
    spec, result = specs[name], []
    for old in roots:
        if old['id'][0] != spec['condition']:
            continue
        task, order = copy.deepcopy(old['task']), old['orderedPhysical']
        scale, gap = task['scale'], task['gap_offset']
        if (scale not in (.95, 1, 1.05) or order not in (['A', 'B'], ['B', 'A']) or
                gap not in ((-5, 0, 5) if spec['condition'] == 'C2' else (0,))):
            raise ValueError('Original schedule or physical order differs')
        logical = [(spec['centres'][0]+gap)*scale, (spec['centres'][1]-gap)*scale]
        task['prior_centres'] = [logical[('A', 'B').index(side)] for side in order]
        task['prior_spreads'] = [spec['spreads'][('A', 'B').index(side)]*scale for side in order]
        task['max_assessments'] = 20
        if task['total_millihours'] <= 5*task['cost_millihours'] or task['cost_millihours'] <= 0:
            raise ValueError('Infeasible budget')
        result.append({'id': list(old['id']), 'task': task, 'orderedPhysical': list(order),
                       'orderProof': copy.deepcopy(old['orderProof']),
                       'baselineRootSHA256': inputs.digest(old), 'variant': name})
    if len(result) != 90 or len({tuple(x['id']) for x in result}) != 90:
        raise ValueError('Exactly 90 distinct original roots required')
    request = [{'id': x['id'], 'centres': x['task']['prior_centres'],
                'spreads': x['task']['prior_spreads']} for x in result]
    helper = Path(__file__).with_name('perturbed_tutoring_source.cjs')
    run = subprocess.run([node, str(helper)], input=json.dumps(request), text=True, capture_output=True, check=True)
    values = json.loads(run.stdout)
    if len(values) != 90:
        raise ValueError('Incomplete native prior roster')
    for root, value in zip(result, values):
        if value['id'] != root['id'] or len(value['logs']) != 2 or any(len(x) != 100 for x in value['logs']):
            raise ValueError('Native prior identity differs')
        root['logsHex'] = [[float(x).hex() for x in row] for row in value['logs']]
        root['logBits'] = [[struct.pack('>d', float(x)).hex() for x in row] for row in value['logs']]
    return inputs.render(result, node)
