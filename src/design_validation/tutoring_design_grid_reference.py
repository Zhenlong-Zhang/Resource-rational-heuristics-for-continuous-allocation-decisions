"""Independent structural check for transformed scientific roots."""
import copy
import math
import struct
from .strategy_cards import inputs


def verify(baselines, generated, parameters, node):
    grid = {'C2': ((30,40,50,60,70),(1,2,3,4),(4,6,8,12),(.5,1.2,2),(125,135,145,150,160,170)),
            'C3': ((40,50,60,70),(12,18,24,30),(1,2,3,4,6,8,12),(.1,.25,.5,1,1.5),(125,135,145,155,170,185))}
    axes = ('gap','prior','report','fee','budget')
    if (set(parameters) != {'condition', *axes} or parameters.get('condition') not in grid or
            any(parameters[k] not in allowed for k, allowed in zip(axes, grid[parameters['condition']]))):
        raise ValueError('Design outside frozen grid')
    originals = {tuple(root['id']): root for root in baselines if root['id'][0] == parameters['condition']}
    if len(originals) != 90 or len(generated) != 90 or {tuple(r['id']) for r in generated} != set(originals):
        raise ValueError('Incomplete or duplicated transformed root roster')
    for root in generated:
        old = originals[tuple(root['id'])]
        if root['baselineRootSHA256'] != inputs.digest(old):
            raise ValueError('Baseline root binding differs')
        order, task = old['orderedPhysical'], old['task']
        if root['variant'] != 'multi-axis-fresh' or root['designParameters'] != parameters or root['orderedPhysical'] != order or root['orderProof'] != old['orderProof']:
            raise ValueError('Changed variant or physical mapping')
        expected = copy.deepcopy(task)
        gap = parameters['gap']
        centres = [(float(60-gap/2) + float(task['gap_offset'])) * float(task['scale']),
                   (float(60+gap/2) - float(task['gap_offset'])) * float(task['scale'])]
        expected['prior_centres'] = [centres[0 if side == 'A' else 1] for side in order]
        expected['prior_spreads'] = [float(parameters['prior']) * task['scale'] for side in order]
        expected['report_width'] = float(parameters['report']) * task['scale']
        expected['total_millihours'] = math.floor(float(parameters['budget']) * task['scale'] * 1000 + .5)
        expected['cost_millihours'] = math.floor(float(parameters['fee']) * task['scale'] * 1000 + .5)
        expected['max_assessments'] = 20
        if root['task'] != expected or expected['total_millihours'] <= 5 * expected['cost_millihours']:
            raise ValueError('Changed task or infeasible budget')
        if root['display']['id'] != root['id'] or root['display']['priorLogBits'] != root['logBits']:
            raise ValueError('Changed display mapping')
        if root['logBits'] != [[struct.pack('>d', float.fromhex(x)).hex() for x in row]
                               for row in root['logsHex']]:
            raise ValueError('Prior bits differ')
        for index, (centre, spread) in enumerate(zip(expected['prior_centres'], expected['prior_spreads'])):
            values = [-0.5 * ((n - centre) / spread) ** 2 for n in range(1, 101)]
            peak = max(values)
            normalizer = peak + math.log(sum(math.exp(v - peak) for v in values))
            observed = [float.fromhex(x) for x in root['logsHex'][index]]
            if len(observed) != 100 or any(not math.isfinite(a) or abs(a - (b - normalizer)) > 1e-10
                                            for a, b in zip(observed, values)):
                raise ValueError('Independent prior reconstruction differs')
    replay = inputs.render([dict(r) for r in generated], node)
    if any(a['display'] != b['display'] for a, b in zip(generated, replay)):
        raise ValueError('Native display replay differs')
    return {'status': 'PASS', 'scope': 'independent Python prior tolerance and native display replay'}
