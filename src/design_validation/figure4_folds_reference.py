"""Independent exact fold reader; callers authenticate each row's price, epoch and source."""

from math import gcd


class InvalidInput(ValueError):
    """The normalized input or frozen fold identity is invalid."""


def _integer(value):
    return type(value) is int


def _ratio(numerator, denominator=1):
    if not _integer(numerator) or not _integer(denominator) or denominator == 0:
        raise InvalidInput("invalid rational integers or zero denominator")
    if denominator < 0:
        numerator, denominator = -numerator, -denominator
    common = gcd(abs(numerator), denominator)
    return numerator // common, denominator // common


def _add(left, right):
    return _ratio(left[0] * right[1] + right[0] * left[1], left[1] * right[1])


def _subtract(left, right):
    return _ratio(left[0] * right[1] - right[0] * left[1], left[1] * right[1])


def _multiply(left, right):
    return _ratio(left[0] * right[0], left[1] * right[1])


def _divide(left, right):
    if right[0] == 0:
        raise InvalidInput("division by zero")
    return _ratio(left[0] * right[1], left[1] * right[0])


def _saved_pair(value):
    """Accept a canonical reduced pair of decimal integer strings in [0, 1]."""
    if (type(value) is not list or len(value) != 2
            or any(type(item) is not str or not item for item in value)):
        raise InvalidInput("higherNeedShare must be a two-string rational pair")
    try:
        numbers = tuple(int(item) for item in value)
    except ValueError as exc:
        raise InvalidInput("higherNeedShare has a non-integer component") from exc
    if [str(numbers[0]), str(numbers[1])] != value or numbers[1] <= 0:
        raise InvalidInput("higherNeedShare pair is not canonically encoded")
    result = _ratio(*numbers)
    if result != numbers or result[0] < 0 or result[0] > result[1]:
        raise InvalidInput("higherNeedShare must be reduced and in [0, 1]")
    return result


def _show(value):
    return [str(value[0]), str(value[1])]


def read_fold(rows, *, variant, block, price, replicates=None):
    """Independently compute a 100-before-ties intercept OLS slope.

    `block` is 0..182; absent an explicit roster it selects repetitions
    2+10*block through 11+10*block.
    All ten stable main IDs must occur once in each of the ten repetitions.
    Each normalized row has replicateId, variant, main, latentDisplayed,
    initialBudget, higherNeedShare, nonTie, status and reason. Needs are integer
    categories; higherNeedShare is an exact pair for every non-tie
    row. Tie metadata must match the saved endpoint convention: an exact tie
    has nonTie=False, status='exact_tie', reason='equal_true_needs'; otherwise
    nonTie=True, status='complete', reason=None. Shares for every price must
    be supplied upstream. Exact ties contribute to the roster but not OLS.
    The caller authenticates each row's price, epoch and source.
    """
    if not _integer(variant) or not 0 <= variant <= 8:
        raise InvalidInput("variant must be an integer from 0 through 8")
    if not _integer(block) or not 0 <= block <= 182:
        raise InvalidInput("block must be an integer from 0 through 182")
    if price not in ("rho_0", "rho_0.00001", "rho_0.0001", "rho_0.001", "rho_geometric_0.001_0.01", "rho_0.01"):
        raise InvalidInput("price is outside the six cells")
    if type(rows) is not list or len(rows) != 100:
        raise InvalidInput("the fold must contain exactly 100 source rows")

    first_rep = 2 + 10 * block
    reps = list(range(first_rep, first_rep + 10)) if replicates is None else replicates
    if type(reps) is not list or len(reps) != 10 or any(not _integer(r) or r < 1 for r in reps) or len(set(reps)) != 10:
        raise InvalidInput("expected ten unique positive replicate IDs")
    expected = {(rep, main) for rep in reps
                for main in range(1, 11)}
    seen = set()
    ties = []
    points = []
    required = {"replicateId", "variant", "main", "latentDisplayed",
                "initialBudget", "higherNeedShare", "nonTie", "status", "reason"}

    for row in rows:
        if type(row) is not dict or not required.issubset(row):
            raise InvalidInput("missing required normalized row fields")
        rep, row_variant, main = row["replicateId"], row["variant"], row["main"]
        if not all(_integer(v) for v in (rep, row_variant, main)):
            raise InvalidInput("row identities must be integers")
        key = rep, main
        if row_variant != variant or key not in expected or key in seen:
            raise InvalidInput("unexpected or duplicate stable row identity")
        seen.add(key)
        budget, needs = row["initialBudget"], row["latentDisplayed"]
        if not _integer(budget) or budget <= 0:
            raise InvalidInput("initial budget must be a positive integer")
        if (type(needs) is not list or len(needs) != 2
                or any(not _integer(v) or not 1 <= v <= 100 for v in needs)):
            raise InvalidInput("displayed need pair must use valid integer categories")
        first, second = needs
        non_tie = first != second
        expected_status = "complete" if non_tie else "exact_tie"
        expected_reason = None if non_tie else "equal_true_needs"
        if (type(row["nonTie"]) is not bool or row["nonTie"] != non_tie
                or row["status"] != expected_status or row["reason"] != expected_reason):
            raise InvalidInput("tie metadata disagrees with displayed true needs")
        if first == second:
            ties.append([rep, main])
            continue
        x = _ratio(1000 * abs(first - second), budget)
        y = _saved_pair(row["higherNeedShare"])
        points.append((x, y))

    if seen != expected:
        raise InvalidInput("fold roster is incomplete")

    denominator = (0, 1)
    numerator = (0, 1)
    for i, (x_i, y_i) in enumerate(points):
        for x_j, y_j in points[i + 1:]:
            dx = _subtract(x_i, x_j)
            dy = _subtract(y_i, y_j)
            denominator = _add(denominator, _multiply(dx, dx))
            numerator = _add(numerator, _multiply(dx, dy))

    n = len(points)
    defined = n >= 2 and denominator[0] > 0
    reason = None if defined else ("fewer_than_two_non_ties" if n < 2
                                   else "constant_non_tie_gap")
    return {"variant": variant, "block": block, "price": price,
            "replicateIds": sorted(reps), "beforeTies": 100,
            "nonTies": n, "ties": sorted(ties),
            "status": "defined" if defined else "undefined", "reason": reason,
            "rank": 2 if defined else (1 if n else 0),
            "pairwiseNumerator": _show(numerator),
            "pairwiseDenominator": _show(denominator),
            "slope": _show(_divide(numerator, denominator)) if defined else None}


def read_schedules(folds):
    """Independently reduce nine reader outputs, preserving undefined cases."""
    if type(folds) is not list or len(folds) != 9:
        raise InvalidInput('expected nine schedules')
    if {f['variant'] for f in folds} != set(range(9)) or len({(f['block'], f['price']) for f in folds}) != 1:
        raise InvalidInput('inconsistent schedule identities')
    rosters = [f['replicateIds'] for f in folds]
    if any(type(r) is not list or len(r) != 10 or any(not _integer(x) or x < 1 for x in r)
           or r != sorted(set(r)) for r in rosters) or any(r != rosters[0] for r in rosters[1:]):
        raise InvalidInput('mixed or invalid replicate rosters')
    missing = sorted(f['variant'] for f in folds if f['status'] != 'defined')
    if missing:
        return {'defined': False, 'undefinedVariants': missing, 'meanSlope': None, 'sampleVariance': None}
    total = (0, 1)
    values = []
    for fold in folds:
        pair = fold['slope']
        numbers = (int(pair[0]), int(pair[1]))
        if _show(_ratio(*numbers)) != pair:
            raise InvalidInput('noncanonical slope')
        total = _add(total, numbers)
        values.append(numbers)
    mean = _divide(total, (9, 1))
    squares = (0, 1)
    for value in values:
        difference = _subtract(value, mean)
        squares = _add(squares, _multiply(difference, difference))
    return {'defined': True, 'undefinedVariants': [], 'meanSlope': _show(mean),
            'sampleVariance': _show(_divide(squares, (8, 1)))}
