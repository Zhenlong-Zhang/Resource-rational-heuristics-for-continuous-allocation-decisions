"""Independent structural check for transformed scientific roots."""
import copy
import math
import struct
from .strategy_cards import inputs


def verify(baselines, generated, variant, spec, node):
    originals = {tuple(root['id']): root for root in baselines if root['id'][0] == spec['condition']}
    if len(originals) != 90 or len(generated) != 90 or {tuple(r['id']) for r in generated} != set(originals):
        raise ValueError('Incomplete or duplicated transformed root roster')
    for root in generated:
        old = originals[tuple(root['id'])]
        if root['baselineRootSHA256'] != inputs.digest(old):
            raise ValueError('Baseline root binding differs')
        order, task = old['orderedPhysical'], old['task']
        if root['variant'] != variant or root['orderedPhysical'] != order or root['orderProof'] != old['orderProof']:
            raise ValueError('Changed variant or physical mapping')
        expected = copy.deepcopy(task)
        centres = [(spec['centres'][0] + task['gap_offset']) * task['scale'],
                   (spec['centres'][1] - task['gap_offset']) * task['scale']]
        expected['prior_centres'] = [centres[0 if side == 'A' else 1] for side in order]
        expected['prior_spreads'] = [spec['spreads'][0 if side == 'A' else 1] * task['scale'] for side in order]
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
