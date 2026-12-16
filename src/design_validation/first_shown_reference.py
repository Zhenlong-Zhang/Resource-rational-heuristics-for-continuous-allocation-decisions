"""Independent continuous-law and ledger check for first-shown asking."""
from .strategy_cards import ask_lower_reference


def check(root, result):
    order = root['orderedPhysical']
    if order not in (['A', 'B'], ['B', 'A']):
        raise ValueError('Physical/display mapping')
    if (result.get('schema') != 'first-shown-ask-displayed-lower-v1' or
            result.get('physicalRecipient') != order[0] or result.get('orderedSlot') != 0):
        raise ValueError('First-shown identity')
    # The independent reader recomputes the law, all branches and the ledger.
    adapted_root = dict(root, orderedPhysical=['A', 'B'])
    adapted_result = dict(result, schema='fixed-physical-a-ask-displayed-lower-v1',
                          physicalRecipient='A')
    return ask_lower_reference.check(adapted_root, adapted_result)
