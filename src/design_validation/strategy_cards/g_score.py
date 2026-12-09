"""Conditional G root score with separate trace and numerical checks."""
from fractions import Fraction
from ..operation_costs import noask, reference_math
from . import common_cost_baselines, external_bounds, g_actor_reference


def evaluate(root):
    state = common_cost_baselines.evaluate_g(root)
    task, actor = root['task'], state['actor']
    trace = g_actor_reference.verify(root['display']['root'], task['total_millihours'],
                                     task['loss_multiplier'], actor, state['ledger'])
    if state['certificate']['status'] != 'CERTIFIED_UNIQUE':
        return {'id': root['id'], 'status': 'UNRESOLVED', 'state': state, 'traceCheck': trace,
                'gpa': None, 'scope': 'conditional on caller-bound root; no complete value'}
    index = actor['chosen']
    score = noask.score(root, index, external_bounds, {})
    laws = [reference_math.law(tuple(row)) for row in root['logsHex']]
    utilities = reference_math.add(
        reference_math.dot(laws[0], reference_math.utility(task['total_millihours'], index)),
        reference_math.dot(laws[1], reference_math.utility(task['total_millihours'], 1000-index)))
    baseline, scale = 2*Fraction(task['gpa_baseline']), Fraction(task['gpa_scale'])
    reference = reference_math.add((baseline, baseline), reference_math.mul((scale, scale), utilities))
    reference_math.contains(score, reference, 'Independent G root GPA')
    return {'id': root['id'], 'status': 'CERTIFIED_UNIQUE', 'state': state, 'traceCheck': trace,
            'gpa': score, 'scope': 'conditional on caller-bound root; not historical parity'}
