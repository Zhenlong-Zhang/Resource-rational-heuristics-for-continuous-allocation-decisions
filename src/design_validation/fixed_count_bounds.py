"""Conditional fixed-question bounds for independently authenticated ideal-law inputs."""
from fractions import Fraction as F
from math import isqrt

import numpy as np

D = 1 << 160
P = 1 << 31
U = 1 << 25
# At most 100^3 terms in any coefficient, each at most D^3.
STRIDE = 64  # 512 bits per coefficient


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def lower(rows):
    require(len(rows) == 100, "support")
    for a, b in rows:
        require(type(a) is int and type(b) is int and 0 <= a <= b <= D, "dyadic")
    require(sum(a for a, _ in rows) <= D <= sum(b for _, b in rows), "normalization")
    return [a for a, _ in rows]


def powers(weights):
    """Integer polynomial powers by carry-free Kronecker substitution."""
    poly = int.from_bytes(b''.join(x.to_bytes(STRIDE, 'little') for x in weights), 'little')
    result = []
    for k in range(4):
        raw = (poly ** k).to_bytes((99 * k + 1) * STRIDE, 'little')
        row = [int.from_bytes(raw[j:j+STRIDE], 'little') for j in range(0, len(raw), STRIDE)]
        require(sum(row) == sum(weights) ** k, "convolution mass")
        result.append(row)
    return result


def groups(prior, spectra):
    out = []
    for k in range(4):
        mass, conditional = [], []
        for s in range(99 * k + 1):
            joint = [p * spectra[i][k][s] for i, p in enumerate(prior)]
            m = sum(joint)
            mass.append(m)
            conditional.append([(P * x // m if m else 0) for x in joint])
        require(sum(mass) <= D ** (k + 1), "group submass")
        out.append((mass, np.array(conditional, dtype=np.int64)))
    return out


def loss(delta, divisor, negative_factor=1):
    """Round the shifted loss down, flooring a loss radical before multiplication."""
    t = abs(delta) * U * U
    root = isqrt(t // divisor)
    if delta < 0:
        return 14 * U + negative_factor * root
    return 14 * U - root - int(root * root * divisor != t)


def grid(budget):
    require(type(budget) is int and 0 < budget < 196000, "utility support")
    table = np.array([[loss(budget * j - 1000000 * n, 1000000, 2)
                       for j in range(1001)] for n in range(1, 101)], dtype=np.int64)
    require(0 <= table.min() <= table.max() <= 34 * U, "range")
    return table


def full_info(prior, budget):
    """Expected continuous full-information quality upper, using prior submass."""
    penalty = 0
    for n, a in enumerate(prior[0], 1):
        for m, b in enumerate(prior[1], 1):
            z = budget - 1000 * (n + m)
            # This is a joint utility, so its shift is 28 rather than 14.
            penalty += a * b * (14 * U + loss(z * (2 if z >= 0 else 3), 1000))
    return 28 - F(penalty, D * D * U)


def info(left, right, table, k):
    """Bayes grid upper for a fixed order, given exactly k successful reports."""
    a, x = left
    b, y = right
    require(len(a) * len(b) and len(a) + len(b) == 99 * k + 2, "sum roster")
    # No accumulated entry can exceed 68*P*U < 2^63, including intermediate dots.
    first, second = x @ table, np.ascontiguousarray((y @ table)[:, ::-1])
    regret = 0
    for m, row in zip(a, first):
        if m:
            best = np.min(second + row, axis=1)
            regret += m * sum(n * int(v) for n, v in zip(b, best))
    return 28 - F(regret, D ** (k + 2) * P * U)


def produce(task, law):
    require(type(task['total_millihours']) is int and type(task['cost_millihours']) is int and
            task['cost_millihours'] > 0 and task['total_millihours'] > 5 * task['cost_millihours'],
            'Positive integer cost and sufficient initial budget required')
    ev = law["evaluatorOnly"]
    require(law["dyadicDenominator"] == D and len(ev["prior"]) == 2 and
            len(ev["channel"]) == 100, "law")
    baseline = 2 * F(task["gpa_baseline"])
    scale = F(task["gpa_scale"])
    require(scale > 0 and task["alpha"] == .5 and task["loss_multiplier"] == 2 and
            task["allocation_denominator"] == 1000, "payoff")
    prior = list(map(lower, ev["prior"]))
    spectra = [powers(lower(r)) for r in ev["channel"]]
    a, b = [groups(p, spectra) for p in prior]
    rows = {}
    for k in (1, 3, 4, 5):
        budget = task["total_millihours"] - k * task["cost_millihours"]
        table = grid(budget)
        long, short = (k+1)//2, k//2
        first = info(a[long], b[short], table, k)
        last = first if short == long else info(a[short], b[long], table, k)
        pi = baseline + scale * full_info(prior, budget)
        report = baseline + scale * (first + last) / 2
        rows[str(k)] = dict(remaining=budget, continuousPIUpper=str(pi),
                            reportUpper=str(report), upper=str(min(pi, report)))
    return rows
