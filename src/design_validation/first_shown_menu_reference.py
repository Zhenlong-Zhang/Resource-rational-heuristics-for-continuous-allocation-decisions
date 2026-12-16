"""Independent check of the extra first-shown menu price point."""
from fractions import Fraction


def verify(rows, output):
    conditions = {'C1', 'C2', 'C3', 'C4', 'C5'}
    cards_expected = {'E', 'G', 'H', 'L', 'Q', 'F'}
    if set(output['conditions']) != conditions or any(set(cards) != cards_expected
                                                        for cards in output['conditions'].values()):
        raise ValueError('Incomplete output condition or card roster')
    groups = {}
    for row in rows:
        key = row['condition'], row['card']
        groups.setdefault(key, []).append(row)
    if set(groups) != {(c, card) for c in conditions for card in ('E', 'G', 'H', 'L', 'Q', 'N')}:
        raise ValueError('Incomplete input condition or card roster')
    expected = {(v, m) for v in range(9) for m in range(1, 11)}
    if any(len(values) != 90 or {(r['variant'], r['main']) for r in values} != expected
           for values in groups.values()):
        raise ValueError('Missing or duplicated root coordinate')
    rho = Fraction.from_float(0.0001)
    if output['additionalPrice'] != str(rho):
        raise ValueError('Additional price identity differs')
    for condition, cards in output['conditions'].items():
        for public_card, value in cards.items():
            card = 'N' if public_card == 'F' else public_card
            entries = groups[condition, card]
            if len(entries) != 90:
                raise ValueError('Incomplete card')
            own_gpa_lower = sum((Fraction(x['gpa'][0]) for x in entries), Fraction()) / 90
            own_time_upper = sum((Fraction(x['seconds'][1]) for x in entries), Fraction()) / 90
            strict = True
            for other in cards:
                if other == public_card:
                    continue
                rival = groups[condition, 'N' if other == 'F' else other]
                upper = sum((Fraction(x['gpa'][1]) for x in rival), Fraction()) / 90
                lower_time = sum((Fraction(x['seconds'][0]) for x in rival), Fraction()) / 90
                strict = strict and own_gpa_lower - upper - rho * (own_time_upper - lower_time) > 0
            if value['strictAt0001'] is not strict:
                raise ValueError('Additional price comparison differs')
    return {'status': 'PASS', 'scope': 'independent extra-price comparison, supplied root rows'}
