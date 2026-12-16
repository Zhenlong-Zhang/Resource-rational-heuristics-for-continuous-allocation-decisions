"""Conditional six-card comparison with first-displayed asking as F."""
from fractions import Fraction

from .strategy_cards import menu_costs, menu_costs_reference


def combine(root, six, first):
    """Replace N only after the caller independently checks both root results."""
    if six.get('id') != root['id'] or six.get('status') != 'CHECKED_CONDITIONAL_ROOT':
        raise ValueError('Unresolved or mismatched six-card root')
    if first.get('schema') != 'first-shown-ask-displayed-lower-v1':
        raise ValueError('First-shown member required')
    if first.get('physicalRecipient') != root['orderedPhysical'][0] or first.get('orderedSlot') != 0:
        raise ValueError('First-shown recipient mismatch')
    original = six['rows']
    if len(original) != 6 or {r['card'] for r in original} != set(menu_costs.CARDS):
        raise ValueError('Incomplete original root roster')
    rows = [dict(r) for r in original if r['card'] != 'N']
    rows.append({'condition': root['id'][0], 'variant': root['id'][1], 'main': root['id'][2],
                 # The existing independent reducer calls the sixth slot N.
                 'card': 'N', 'gpa': first['expectedGPAInterval'],
                 'seconds': first['expectedMemberSecondsInterval']})
    return rows


def evaluate(rows):
    """Independently check the full 450-root reduction before labeling F."""
    result = menu_costs.evaluate(rows)
    check = menu_costs_reference.verify(rows, result)
    means = menu_costs.reduce_rows(rows)
    point = Fraction.from_float(0.0001)
    for condition, cards in result['conditions'].items():
        for card, entry in cards.items():
            entry['strictAt0001'] = all(menu_costs.strictly_better(means[condition][card],
                                        means[condition][other], point)
                                        for other in menu_costs.CARDS if other != card)
        cards['F'] = cards.pop('N')
    return {'schema': 'first-shown-six-menu-v1', 'conditions': result['conditions'],
            'pointPrice': result['pointPrice'], 'additionalPrice': str(point),
            'maximumPrice': result['maximumPrice'], 'check': check,
            'scope': ('fresh conditional intervals; F asks first shown; false strict flags mean not certified, '
                      'not necessarily inferior; no historical parity or human timing')}
