"""Fresh no-question identity check for the source-binary64 adaptive rule.

This checks the current numerical runtime on caller-bound roots. It generates
no latent needs or reports, and it does not authenticate historical execution.
"""
from fractions import Fraction
from .. import bounded_task
from . import adaptive, adaptive_reference, cheap_card_costs, g_score


def evaluate(root):
    identity = root['id']
    if (type(identity) is not list or len(identity) != 3 or identity[0] not in ('C1', 'C2', 'C4')
            or type(identity[1]) is not int or not 0 <= identity[1] < 9
            or type(identity[2]) is not int or not 1 <= identity[2] <= 10):
        raise ValueError('Expected a C1/C2/C4 fixed-design root')
    budget = root['task']['total_millihours']
    proof = adaptive.Policy(root, bounded_task, None).compare(root, budget, [[], []])
    stop, asks, targets = adaptive_reference.internal(root, budget, [[], []])
    expected_asks = {k: (v, v) for k, v in asks.items()}
    got_asks = {int(k): tuple(map(Fraction, v)) for k, v in proof['asks'].items()}
    if (tuple(map(Fraction, proof['stop'])) != (stop, stop) or got_asks != expected_asks
            or proof['terminalIndexTieSet'] != targets or proof['orderedHistory'] != [[], []]):
        return {'id': identity, 'status': 'UNRESOLVED_NUMERICAL_DISAGREEMENT',
                'scope': 'current-runtime independent operands differ; no identity claim'}
    if asks and max(asks.values()) > stop:
        return {'id': identity, 'status': 'UNRESOLVED_ACTIVE_SEARCH',
                'scope': 'fresh initial action asks; no no-question alias'}
    if len(targets) != 1 or proof['certifiedTarget'] != targets[0]:
        return {'id': identity, 'status': 'UNRESOLVED_TERMINAL_TIE',
                'scope': 'no unique initial terminal index'}
    alias = 'L' if identity[0] == 'C4' else 'G'
    if alias == 'G':
        other = g_score.evaluate(root)
        if other['status'] != 'CERTIFIED_UNIQUE':
            return {'id': identity, 'status': 'UNRESOLVED_G_CERTIFICATE',
                    'scope': 'comparator not independently certified'}
        index, score = other['state']['actor']['chosen'], other['gpa']
    else:
        other = cheap_card_costs.evaluate(root)
        card = next(row for row in other['rows'] if row['card'] == 'L')
        index, score = card['index'], card['gpa']
    if index != targets[0]:
        return {'id': identity, 'status': 'UNRESOLVED_DIFFERENT_TARGET',
                'scope': 'fresh adaptive and comparator allocations differ'}
    return {'id': identity, 'status': 'CANDIDATE_NO_QUESTION_ALIAS', 'alias': alias,
            'target': index, 'budget': budget, 'gpa': score,
            'initialStop': proof['stop'], 'initialAsks': proof['asks'],
            'partialEventCost': {'seconds': '273/20', 'completePersonalCost': False},
            'costScope': 'partial-event member: compare 10, selection 1, response 53/20 seconds; extra costs unmodeled',
            'scope': 'current-runtime root and independent operands; no historical parity or sampled path'}
