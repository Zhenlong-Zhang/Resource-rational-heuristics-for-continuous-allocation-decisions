"""Ask the first displayed person once, then allocate to the displayed lower.

The calculation is a fresh ideal-continuous-law evaluation, not a historical
replay. The underlying fixed-A implementation and source identity are unchanged.
"""
from .strategy_cards import ask_lower


def evaluate(root):
    order = root['orderedPhysical']
    if order not in (['A', 'B'], ['B', 'A']):
        raise ValueError('Physical/display mapping')
    # Relabel only the adapter: ordered priors and displays remain untouched.
    adapted = dict(root, orderedPhysical=['A', 'B'])
    result = ask_lower.evaluate(adapted)
    result['schema'] = 'first-shown-ask-displayed-lower-v1'
    result['physicalRecipient'] = order[0]
    return result
