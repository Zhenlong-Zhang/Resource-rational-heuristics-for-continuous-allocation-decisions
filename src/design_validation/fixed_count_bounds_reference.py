"""Independent fixed-question reader without producer imports or packed powers."""
from fractions import Fraction
from math import isqrt

import numpy as np


def atoms(row):
    if len(row) != 100 or any(len(r) != 2 or any(type(x) is not int for x in r)
                              or not 0 <= r[0] <= r[1] <= 2**160 for r in row):
        raise ValueError("invalid atom")
    low, high = zip(*row)
    if sum(low) > 2**160 or sum(high) < 2**160:
        raise ValueError("mass")
    return low


def convolutions(channels):
    """Direct recurrence in Python integers for each successive ordered report."""
    stages = [[[1] for _ in range(100)]]
    for i in range(1,4):
        result = []
        for prev, vector in zip(stages[-1], channels):
            acc = [0] * (99*i + 1)
            for y, value in enumerate(vector):
                if value:
                    for index, coeff in enumerate(prev, y):
                        acc[index] += coeff * value
            if sum(acc) != sum(vector)**i:
                raise ArithmeticError("loss of mass")
            result.append(acc)
        stages.append(result)
    return stages


def compress(priors, stages):
    compressed = {}
    for index, likelihoods in enumerate(stages):
        for side, prior in enumerate(priors):
            weights = [[value * p for value in cells] for p, cells in zip(prior, likelihoods)]
            totals = list(map(sum, zip(*weights)))
            matrix = [[(a << 31) // max(1, b) for a, b in zip(row, totals)] for row in weights]
            if sum(totals) > 1 << (160*(1+index)) or max(map(sum, zip(*matrix))) > 2**31:
                raise ArithmeticError("subprobability")
            compressed[index, side] = (totals, np.asarray(matrix, dtype=np.int64))
    return compressed


def upper_root(difference, denominator, factor):
    """Ceiling of signed utility in units of 2^-25. Positive side by ceil identity."""
    numerator = abs(difference) << 50
    if difference > 0:
        return 1 + isqrt((numerator - 1) // denominator)
    return -factor * isqrt(numerator // denominator)


def reference_pi(priors, amount):
    total = [0] * 199
    for i, w in enumerate(priors[1]):
        for j, v in enumerate(priors[0]):
            total[i + j] += v*w
    value = 0
    for s, weight in enumerate(total, 2):
        gap = amount - s*1000
        top = upper_root((3 if gap < 0 else 2) * gap, 1000, 1)
        value += weight * (top - (28 << 25))
    return 28 + Fraction(value, 1 << 345)


def values(amount):
    if not (type(amount) is int and 0 < amount < 196000):
        raise ValueError("budget")
    data = np.array([[upper_root(share*amount - need*10**6, 10**6, 2) - (14 << 25)
                      for need in range(1,101)] for share in range(1001)], dtype=np.int64)
    if int(data.min()) < -(34 << 25) or int(data.max()) > 0:
        raise ArithmeticError("utility offset")
    return data


def order_value(by_side, steps, start, scores):
    n = sum(1 for i in range(steps) if (start + i) % 2 == 0)
    x, left = by_side[n, 0]
    y, right = by_side[steps - n, 1]
    # j indexes the first slot. Maximize negative penalties, traversing second slot first.
    a = scores @ left
    b = scores[::-1] @ right
    acc = 0
    for col, probability in enumerate(y):
        maxima = np.max(a + b[:, col:col+1], axis=0).tolist()
        acc += probability * sum(i*j for i, j in zip(x, maxima))
    return 28 + Fraction(acc, 1 << (56 + 160*(steps+2)))


def reconstruct(task, law):
    if law["dyadicDenominator"] != 2**160 or (
        task["alpha"], task["allocation_denominator"], task["loss_multiplier"]) != (0.5, 1000, 2):
        raise ValueError("wrong model")
    priors = [atoms(row) for row in law["evaluatorOnly"]["prior"]]
    kernel = [atoms(row) for row in law["evaluatorOnly"]["channel"]]
    if len(priors) != 2 or len(kernel) != 100:
        raise ValueError("wrong support")
    by_side = compress(priors, convolutions(kernel))
    factor, base = Fraction(task["gpa_scale"]), 2*Fraction(task["gpa_baseline"])
    if factor <= 0:
        raise ValueError("wrong scale")
    answer = {}
    for steps in (5,4,3,1):
        remaining = task["total_millihours"] - steps*task["cost_millihours"]
        v = values(remaining)
        pi = reference_pi(priors, remaining)
        upper = order_value(by_side, steps, 0, v)
        if steps % 2:
            upper = (upper + order_value(by_side, steps, 1, v))/2
        def gpa(x):
            return str(base + factor*x)
        answer[str(steps)] = {"upper":gpa(min(pi,upper)), "reportUpper":gpa(upper),
                              "continuousPIUpper":gpa(pi), "remaining":remaining}
    return answer
