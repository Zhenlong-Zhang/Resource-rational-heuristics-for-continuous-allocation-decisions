"""Directed full-information grid relaxation after fixed paid questions."""
from fractions import Fraction as F
from math import isqrt
import numpy as np

from src.design_validation.strategy_cards import external_bounds


def utility_table(budget, bits=32, *, max_index=1000, needs=range(1, 101)):
    if type(budget) is not int or budget <= 0 or not 0 <= max_index <= 1000:
        raise ValueError('Positive budget and native grid required')
    values = list(needs)
    if not values or any(type(n) is not int or not 1 <= n <= 100 for n in values):
        raise ValueError('Finite need support required')
    unit = 1 << bits
    low = np.empty((max_index + 1, len(values)), dtype=np.int64)
    high = np.empty_like(low)
    for index in range(max_index + 1):
        for column, need in enumerate(values):
            delta = budget*index - need*1000000
            radicand = abs(delta)*unit*unit
            lower = isqrt(radicand // 1000000)
            upper = lower + (lower*lower*1000000 != radicand)
            low[index, column], high[index, column] = ((-2*upper, -2*lower) if delta < 0 else (lower, upper))
    return low, high


def evaluate(root, paid):
    task = root['task']
    if root['id'] != ['C3', 0, 1] or paid not in (4, 5):
        raise ValueError('Only the specified one-root four/five-question relaxation is supported')
    if task['alpha'] != .5 or task['loss_multiplier'] != 2 or task['allocation_denominator'] != 1000:
        raise ValueError('Unsupported utility')
    budget = task['total_millihours'] - paid*task['cost_millihours']
    if budget <= 0 or task['gpa_scale'] <= 0:
        raise ValueError('Positive remaining budget and GPA scale required')
    laws = [external_bounds.prior(tuple(logs)) for logs in root['logsHex']]
    low, high = utility_table(budget)
    total_lo = total_hi = F()
    for a in range(100):
        for b in range(100):
            lo = int(np.max(low[:, a] + low[::-1, b]))
            hi = int(np.max(high[:, a] + high[::-1, b]))
            weight = (laws[0][a][0]*laws[1][b][0], laws[0][a][1]*laws[1][b][1])
            total_lo += lo * (weight[0] if lo >= 0 else weight[1])
            total_hi += hi * (weight[1] if hi >= 0 else weight[0])
    base, scale = 2*F(task['gpa_baseline']), F(task['gpa_scale'])
    score = (base + scale*total_lo/(1 << 32), base + scale*total_hi/(1 << 32))
    return {'schema': 'ideal-perfect-information-bound-v1', 'root': root['id'], 'paidCount': paid,
            'remainingBudget': budget, 'GPAInterval': list(map(str, score)), 'precisionBits': 32,
            'latentPairs': 10000, 'nativeIndices': 1001,
            'scope': 'full-information upper relaxation for ideal successful paid paths; not F4/F5 policy value'}
