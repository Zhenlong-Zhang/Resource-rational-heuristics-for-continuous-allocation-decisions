"""Fresh multi-axis task candidates from the public fixed-design source."""
import copy
import json
import math
from pathlib import Path
import struct
import subprocess
from . import optimization_roots
from .strategy_cards import inputs


def generate(original, parameters, old_recipe, new_recipe, node):
    condition = parameters.get('condition')
    if new_recipe.get('schema') != 'tutoring-design-grid-v1' or condition not in ('C2', 'C3'):
        raise ValueError('Unknown design grid')
    axes = new_recipe[condition]
    if set(parameters) != {'condition', 'gap', 'prior', 'report', 'fee', 'budget'}:
        raise ValueError('Complete parameter identity required')
    if any(parameters[k] not in axes[k] for k in ('gap', 'prior', 'report', 'fee', 'budget')):
        raise ValueError('Parameter outside grid')
    anchor = 'C2-d50' if condition == 'C2' else 'C3-d60-s18'
    roots = optimization_roots.generate(original, anchor, old_recipe, node)
    for root in roots:
        task = root['task']
        scale, offset, order = task['scale'], task['gap_offset'], root['orderedPhysical']
        gap = parameters['gap']
        logical = [(float(60-gap/2)+float(offset))*float(scale),
                   (float(60+gap/2)-float(offset))*float(scale)]
        task['prior_centres'] = [logical[('A', 'B').index(side)] for side in order]
        task['prior_spreads'] = [float(parameters['prior'])*scale]*2
        task['report_width'] = float(parameters['report'])*scale
        task['total_millihours'] = math.floor(float(parameters['budget'])*scale*1000+.5)
        task['cost_millihours'] = math.floor(float(parameters['fee'])*scale*1000+.5)
        if not task['total_millihours'] > 5*task['cost_millihours'] > 0 or task['max_assessments'] != 20:
            raise ValueError('Five-debit capped feasibility')
        root['designParameters'] = copy.deepcopy(parameters)
        root['variant'] = 'multi-axis-fresh'
    request = [{'id': r['id'], 'centres': r['task']['prior_centres'],
                'spreads': r['task']['prior_spreads']} for r in roots]
    helper = Path(__file__).with_name('perturbed_tutoring_source.cjs')
    run = subprocess.run([node, str(helper)], input=json.dumps(request), text=True, capture_output=True, check=True)
    values = json.loads(run.stdout)
    if len(values) != 90:
        raise ValueError('Incomplete prior roster')
    for root, value in zip(roots, values):
        if value['id'] != root['id'] or len(value['logs']) != 2 or any(len(x) != 100 for x in value['logs']):
            raise ValueError('Prior identity differs')
        root['logsHex'] = [[float(x).hex() for x in row] for row in value['logs']]
        root['logBits'] = [[struct.pack('>d', float(x)).hex() for x in row] for row in value['logs']]
    return inputs.render(roots, node)
