"""Two-question controller and symbolic costs for the fixed Q strategy.

The controller covers successful requests when budget remains after both
debits. It does not calculate report probabilities, terminal G values, or
behavior on failure or an unaffordable request.
"""
from collections import Counter
from fractions import Fraction


def controllers(ordered_physical, budget, fee):
    if (ordered_physical not in (['A', 'B'], ['B', 'A']) or type(budget) is not int or
            type(fee) is not int or fee <= 0 or budget <= 2*fee):
        raise ValueError('Two successful requests require a positive remaining budget')
    result = []
    for order, slots in enumerate(((0, 1), (1, 0))):
        physical = [ordered_physical[i] for i in slots]
        seq = [('retrieve_rule', 'fixed_two'), ('read_scalar', 'initial_budget'),
               ('read_scalar', 'question_fee'), ('add_subtract', 'fee_plus_fee'),
               ('compare', 'two_question_affordability'), ('random_order_half', 'declared_fair_device')]
        for person in physical:
            seq.extend([('read_scalar', 'physical_label_'+person), ('request_execution', 'request_'+person),
                        ('read_scalar', 'report_'+person), ('read_scalar', 'updated_display_'+person),
                        ('store', 'completed_flag_'+person), ('local_access', 'fixed_sequence_'+person),
                        ('compare', 'sequence_continue_'+person)])
        events = [{'id': f'Q-control-{order}:{i}', 'operation': op, 'coefficientId': op,
                   'count': 1, 'inputRef': ref} for i, (op, ref) in enumerate(seq)]
        counts = Counter(op for op, _ in seq)
        prices = {'retrieve_rule': Fraction(1,4), 'read_scalar': Fraction(1,2),
                  'add_subtract': Fraction(1,2), 'compare': Fraction(1,4),
                  'request_execution': Fraction(53,20)}
        known = sum((prices[k]*n for k, n in counts.items() if k in prices), Fraction())
        result.append({'orderId': order, 'physicalQuestionOrder': physical, 'events': events,
                       'actualQuestionCount': 2, 'gameDebitEach': fee,
                       'remainingBudget': budget-2*fee, 'knownSeconds': str(known),
                       'symbols': {k: counts[k] for k in ('random_order_half', 'store', 'local_access')},
                       'grant': 'fair_coin_and_auto_update; request_execution_excludes_report_reads',
                       'weight': '1/2'})
    return result
