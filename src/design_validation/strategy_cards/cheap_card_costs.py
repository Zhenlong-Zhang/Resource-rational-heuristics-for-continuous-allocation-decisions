"""Three precommitted no-question cards under the declared operation tariff.

The caller supplies a validated public root. These are not a best-of-three
selector, a historical receipt, or a measurement of human time.
"""
from ..operation_costs import inputs, noask, noask_reference
from . import external_bounds


def evaluate(root):
    state = inputs.public_h(root)
    class Workspace:
        def obtain(self, name, context, calculate):
            return calculate()
    full = noask.produce(root, state, external_bounds, Workspace())
    check = noask_reference.verify(root, state, full)
    families = {a['family']: a for a in full['actors']}
    rows = [{'card': card, 'index': families[family]['index'],
             'actor': families[family]['originalActor'], 'ledger': families[family]['ledger'],
             'gpa': families[family]['GPAInterval'],
             'oneSecondMemberSeconds': families[family]['ledger']['oneSecondMemberSeconds']}
            for card, family in (('E', 'ES'), ('H', 'GN'), ('L', 'AL'))]
    return {'id': root['id'], 'rows': rows,
            'check': check,
            'scope': 'fixed no-question procedures; conditional on caller-bound root',
            'costScope': 'declared known coefficients and one-second unknown primitives; not measured time'}
