"""Convert source-checked fresh paid groups into conditional fold fragments."""
from fractions import Fraction
import hashlib

from . import c5_public_reproduction, figure4_folds, figure4_folds_reference, fresh_paid_trajectory

EPOCH = 'fresh_binary64_root_prior_paid_not_historical'


def reduce_schedule(condition, variant, replicates, groups):
    """Independently fit one complete schedule from paired five-price groups."""
    if (condition not in fresh_paid_trajectory.ALLOWED or type(variant) is not int or not 0 <= variant < 9 or
            type(replicates) is not list or replicates != list(range(1, 11)) or type(groups) is not list or
            len(groups) != 100):
        raise ValueError('Expected one complete paid schedule')
    expected = {(main, rep) for main in range(1, 11) for rep in replicates}
    seen, by_price = set(), {price: [] for price in fresh_paid_trajectory.ALLOWED[condition]}
    for group in groups:
        if group.get('historicalEqualityClaim') is not False or len(group.get('endpoints', [])) != len(by_price):
            raise ValueError('Incomplete or historical-labeled group')
        if type(group.get('binding')) is not dict or type(group['binding'].get('rootScientificSHA256')) is not str:
            raise ValueError('Paid source binding required')
        group_sha = hashlib.sha256(c5_public_reproduction.canonical_bytes(group['binding'])).hexdigest()
        prices, group_key, shared = set(), None, None
        for endpoint in group['endpoints']:
            coords, price = endpoint['coordinates'], endpoint['price']
            key = (coords['main'], coords['replicate'])
            if (price not in by_price or price in prices or key not in expected or
                    coords['condition'] != condition or coords['variant'] != variant or
                    endpoint.get('historicalEqualityClaim') is not False):
                raise ValueError('Invalid paid group identity')
            if group_key is not None and key != group_key:
                raise ValueError('Mixed root or replicate inside paired group')
            group_key = key
            invariant = (endpoint['latentDisplayed'], endpoint['logicalToDisplayed'], endpoint['initialBudgetMillihours'])
            if shared is not None and invariant != shared:
                raise ValueError('Paid prices must share the same latent pair and root mapping')
            shared = invariant
            prices.add(price)
            if endpoint['status'] == 'unavailable':
                raise ValueError('Unavailable terminal cannot be represented as a completed fold')
            policy_identity = endpoint.get('policyIdentity', 'current-source-fresh')
            if condition == 'C5' and price == 'rho_0.001' and policy_identity != 'current-source-not-historical-or-adopted-saved-policy':
                raise ValueError('C5 low-price policy identity is missing or incorrect')
            needs = endpoint['latentDisplayed']
            mapping, budget = endpoint['logicalToDisplayed'], endpoint['initialBudgetMillihours']
            remaining, index = endpoint['remainingBudgetMillihours'], endpoint['terminal']['index']
            if (mapping not in (['A', 'B'], ['B', 'A']) or type(budget) is not int or budget <= 0 or
                    type(remaining) is not int or not 0 < remaining <= budget or type(index) is not int or
                    not 0 <= index <= 1000):
                raise ValueError('Invalid intended allocation or remaining budget')
            tie = needs[0] == needs[1]
            if endpoint['status'] != ('tie' if tie else 'eligible'):
                raise ValueError('Paid endpoint tie status differs')
            if tie:
                share = None
            else:
                share_value = Fraction(endpoint['higherNeedShareNumerator'], endpoint['higherNeedShareDenominator'])
                if share_value != Fraction(index if needs[0] > needs[1] else 1000-index, 1000):
                    raise ValueError('Invalid paid endpoint share')
                share = [str(share_value.numerator), str(share_value.denominator)]
            by_price[price].append({'condition': condition, 'price': price, 'epoch': EPOCH,
                                    'variant': variant, 'main': key[0], 'replicateId': key[1],
                                    'latentDisplayed': needs, 'logicalToDisplayed': endpoint['logicalToDisplayed'],
                                    'intendedIndex': index, 'remainingBudgetMillihours': remaining,
                                    'rootScientificSHA256': group['binding']['rootScientificSHA256'],
                                    'groupBindingSHA256': group_sha,
                                    'policyIdentity': policy_identity,
                                    'initialBudget': endpoint['initialBudgetMillihours'], 'nonTie': not tie,
                                    'status': 'exact_tie' if tie else 'complete',
                                    'reason': 'equal_true_needs' if tie else None, 'higherNeedShare': share})
        if prices != set(by_price) or group_key in seen:
            raise ValueError('Duplicate or missing paid price group')
        seen.add(group_key)
    if seen != expected:
        raise ValueError('Missing paid group')
    fragments = []
    for price in sorted(by_price):
        rows = by_price[price]
        left = figure4_folds.compute_fold(rows, variant, 0, price, replicates=replicates)
        right = figure4_folds_reference.read_fold(rows, variant=variant, block=0, price=price, replicates=replicates)
        if (left['slope'] != right['slope'] or left['nBeforeTies'] != right['beforeTies'] or
                left['nAfterTies'] != right['nonTies'] or left['tieIDs'] != right['ties'] or
                left['rank'] != right['rank'] or left['reason'] != right['reason'] or
                left['defined'] != (right['status'] == 'defined')):
            raise ValueError('Independent paid fold fits differ')
        fragments.append({'condition': condition, 'price': price, 'epoch': EPOCH,
                          'variant': variant, 'replicateIds': replicates, 'rows': rows, 'fold': left})
    return {'schema': 'fresh-paid-fold-schedule-v1', 'condition': condition, 'variant': variant,
            'historicalEquivalence': False, 'fragments': fragments,
            'scope': 'fresh paired root-prior paid trajectories; not a historical policy replay'}
