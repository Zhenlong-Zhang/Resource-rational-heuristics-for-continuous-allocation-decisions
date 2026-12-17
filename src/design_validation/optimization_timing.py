"""Extract shared-duration cost operands from independently checked card roots."""
from fractions import Fraction as F
from . import first_shown_menu


def _bounds(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError('Cost interval required')
    lo, hi = map(F, value)
    if lo < 0 or lo > hi:
        raise ValueError('Invalid nonnegative cost interval')
    return lo, hi


def _sum(values):
    pairs = [_bounds(value) for value in values]
    return sum((x[0] for x in pairs), F()), sum((x[1] for x in pairs), F())


def extract(root, six, first):
    """Caller must authenticate and independently verify both root results."""
    rows = first_shown_menu.combine(root, six, first)
    result = []
    cheap = {row['card']: row for row in six['cheap']['rows']}
    for row in rows:
        card = row['card']
        if card in ('E', 'H', 'L'):
            ledger = cheap[card]['ledger']
            known = (F(ledger['knownSeconds']),)*2
            count = sum(ledger['symbols'].values())
            unknown = (F(count),)*2
        elif card == 'G':
            ledger = six['G']['state']['ledger']
            known = (F(ledger['knownSeconds']),)*2
            count = sum(ledger['symbolicUnknownSeconds'].values())
            unknown = (F(count),)*2
        elif card == 'N':
            known = _bounds(first['expectedKnownSecondsInterval'])
            unknown = _sum(first['expectedSymbolCountsIntervals'].values())
        elif card == 'Q':
            known = _sum(order['known'] for order in six['Q']['byOrder'])
            unknown = _sum(value for order in six['Q']['byOrder'] for value in order['symbols'].values())
        else:
            raise ValueError('Unexpected card')
        if min(known[0], unknown[0]) < 0:
            raise ValueError('Negative known time or symbolic count')
        one = _bounds(row['seconds'])
        if not known[0]+unknown[0] <= one[0] <= one[1] <= known[1]+unknown[1]:
            raise ValueError('One-second operand is not enclosed by extracted costs')
        result.append({k: row[k] for k in ('condition', 'variant', 'main', 'card', 'gpa')} |
                      {'known': list(map(str, known)), 'unknownCount': list(map(str, unknown))})
    return result


def at_duration(rows, duration):
    duration = F(duration)
    if duration < 0:
        raise ValueError('Nonnegative operation duration required')
    out = []
    for row in rows:
        known, unknown = _bounds(row['known']), _bounds(row['unknownCount'])
        seconds = (known[0] + duration*unknown[0], known[1] + duration*unknown[1])
        out.append({k: row[k] for k in ('condition', 'variant', 'main', 'card', 'gpa')} |
                   {'seconds': list(map(str, seconds))})
    return out
