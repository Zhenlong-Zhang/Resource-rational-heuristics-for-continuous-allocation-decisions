"""Independent higher-precision full-information grid reconstruction reader."""
from fractions import Fraction as F
from math import isqrt
import numpy as np
from src.design_validation.strategy_cards import external_reference


def endpoints(budget, index, latent, bits=48):
    delta = budget*index - latent*1000000
    unit = 1 << bits
    product = abs(delta)*unit*unit
    lower = isqrt(product // 1000000)
    upper = lower + (lower*lower*1000000 != product)
    return (-2*upper, -2*lower) if delta < 0 else (lower, upper)


def verify(root, candidate):
    task, paid = root['task'], candidate['paidCount']
    if root['id'] != ['C3', 0, 1] or paid not in (4, 5) or candidate['root'] != root['id']:
        raise ValueError('Wrong one-root relaxation')
    budget = task['total_millihours'] - paid*task['cost_millihours']
    if (budget <= 0 or candidate['remainingBudget'] != budget or candidate['latentPairs'] != 10000 or
            candidate['nativeIndices'] != 1001 or candidate['precisionBits'] != 32 or
            task['alpha'] != .5 or task['loss_multiplier'] != 2 or task['allocation_denominator'] != 1000):
        raise ValueError('Wrong grid, task or paid budget')
    laws = [external_reference.root_law(tuple(logs)) for logs in root['logsHex']]
    low = np.empty((1001, 100), dtype=np.int64)
    high = np.empty_like(low)
    for j in range(1001):
        for n in range(1, 101):
            low[j, n-1], high[j, n-1] = endpoints(budget, j, n)
    maxlo = np.full((100, 100), np.iinfo(np.int64).min, dtype=np.int64)
    maxhi = np.full((100, 100), np.iinfo(np.int64).min, dtype=np.int64)
    for j in range(1001):
        maxlo = np.maximum(maxlo, low[j, :, None] + low[1000-j, None, :])
        maxhi = np.maximum(maxhi, high[j, :, None] + high[1000-j, None, :])
    lower = upper = F()
    for a in range(100):
        for b in range(100):
            lo, hi = int(maxlo[a, b]), int(maxhi[a, b])
            wlo = laws[0][a][0]*laws[1][b][0]
            whi = laws[0][a][1]*laws[1][b][1]
            lower += lo*(wlo if lo >= 0 else whi)
            upper += hi*(whi if hi >= 0 else wlo)
    base, scale = 2*F(task['gpa_baseline']), F(task['gpa_scale'])
    inner = (base + scale*lower/(1 << 48), base + scale*upper/(1 << 48))
    outer = tuple(map(F, candidate['GPAInterval']))
    if not outer[0] <= inner[0] <= inner[1] <= outer[1]:
        raise ValueError('Independent PI bound not enclosed')
    return {'status': 'PASS', 'GPAInterval': list(map(str, inner)),
            'scope': 'independent 48-bit grid reconstruction; no F4/F5 policy enumeration'}
