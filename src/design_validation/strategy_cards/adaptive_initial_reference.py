"""Independent conditional readback for a fresh adaptive initial alias."""
from fractions import Fraction
from .. import bounded_task
from ..operation_costs import actor_reference, inputs as cost_inputs, reference_math
from . import adaptive, adaptive_reference, common_cost_baselines, g_actor_reference, g_certificate


def verify(root, row):
    identity = root['id']
    if row.get('id') != identity or identity[0] not in ('C1', 'C2', 'C4'):
        raise ValueError('Root identity differs')
    unresolved = {'UNRESOLVED_NUMERICAL_DISAGREEMENT': 'current-runtime independent operands differ; no identity claim',
                  'UNRESOLVED_ACTIVE_SEARCH': 'fresh initial action asks; no no-question alias',
                  'UNRESOLVED_TERMINAL_TIE': 'no unique initial terminal index',
                  'UNRESOLVED_G_CERTIFICATE': 'comparator not independently certified',
                  'UNRESOLVED_DIFFERENT_TARGET': 'fresh adaptive and comparator allocations differ'}
    if row.get('status') in unresolved:
        if set(row) != {'id', 'status', 'scope'} or row['scope'] != unresolved[row['status']]:
            raise ValueError('Unresolved root cannot carry a score, cost, or ranking')
        return {'status': 'PASS_CONSERVATIVE_UNRESOLVED', 'rootStatus': row['status']}
    if row.get('status') != 'CANDIDATE_NO_QUESTION_ALIAS':
        raise ValueError('Unexpected candidate status')
    if set(row) != {'id', 'status', 'alias', 'target', 'budget', 'gpa', 'initialStop',
                    'initialAsks', 'partialEventCost', 'costScope', 'scope'}:
        raise ValueError('Unexpected candidate fields')
    task = root['task']
    budget = task['total_millihours']
    original = adaptive.Policy(root, bounded_task, None).compare(root, budget, [[], []])
    stop, asks, targets = adaptive_reference.internal(root, budget, [[], []])
    if (tuple(map(Fraction, row['initialStop'])) != (stop, stop) or
            {int(k): tuple(map(Fraction, v)) for k, v in row['initialAsks'].items()}
            != {k: (v, v) for k, v in asks.items()} or
            tuple(map(Fraction, original['stop'])) != (stop, stop) or
            {int(k): tuple(map(Fraction, v)) for k, v in original['asks'].items()}
            != {k: (v, v) for k, v in asks.items()} or
            original['terminalIndexTieSet'] != targets or original['certifiedTarget'] != row['target'] or
            (asks and max(asks.values()) > stop) or len(targets) != 1 or
            row['target'] != targets[0] or row['budget'] != budget):
        raise ValueError('Independent initial decision differs')
    alias = 'L' if identity[0] == 'C4' else 'G'
    if row['alias'] != alias:
        raise ValueError('Unexpected comparator')
    if alias == 'L':
        actor = actor_reference.actor_reference(cost_inputs.public_h(root), 'AL')
        index = actor['target']['index']
    else:
        actor = common_cost_baselines.decide_g(*root['display']['root'], budget, task['loss_multiplier'])
        ledger = common_cost_baselines.price_g_trace(actor)
        g_actor_reference.verify(root['display']['root'], budget, task['loss_multiplier'], actor, ledger)
        cert = g_certificate.certify(root['display']['root'], budget, task['loss_multiplier'], actor)
        if cert['status'] != 'CERTIFIED_UNIQUE':
            raise ValueError('G comparator not uniquely certified')
        index = actor['chosen']
    if index != targets[0]:
        raise ValueError('Comparator target differs')
    laws = [reference_math.law(tuple(logs)) for logs in root['logsHex']]
    values = reference_math.add(reference_math.dot(laws[0], reference_math.utility(budget, index)),
                                reference_math.dot(laws[1], reference_math.utility(budget, 1000-index)))
    base, scale = 2*Fraction(task['gpa_baseline']), Fraction(task['gpa_scale'])
    expected = reference_math.add((base, base), reference_math.mul((scale, scale), values))
    reference_math.contains(row['gpa'], expected, 'Independent conditional GPA')
    if (row['partialEventCost'] != {'seconds': '273/20', 'completePersonalCost': False} or
            row['costScope'] != 'partial-event member: compare 10, selection 1, response 53/20 seconds; extra costs unmodeled' or
            row['scope'] != 'current-runtime root and independent operands; no historical parity or sampled path'):
        raise ValueError('Partial-cost or identity scope differs')
    return {'status': 'PASS_INDEPENDENT_CURRENT_ROOT_ALIAS', 'alias': alias,
            'scope': 'caller-bound root; not historical parity or complete personal cost'}
