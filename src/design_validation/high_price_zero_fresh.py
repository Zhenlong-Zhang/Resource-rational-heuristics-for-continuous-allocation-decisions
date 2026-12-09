"""Conditional C1/C3 equal-split projection from fresh or supplied roots.

The caller supplies finite binary64 CDFs and fixed no-question decisions.  The
53-bit law treats the two recipient draws as independent within each root and
mixes the ten roots equally.  This is not historical action authentication,
historical parity, or a ten-observation OLS calculation.
"""
from fractions import Fraction
import hashlib
import json

from . import high_price_population as producer
from . import high_price_population_reference as reader


def calculate(roots, *, source_identity):
    """Check all 180 supplied roots and independently compute each projection.

    Each root has condition, variant, main, budgetMillihours, firstLogical,
    cdfA, cdfB, initialAsk and index.  The source identity is a caller-supplied
    description, not proof of provenance. CDFs are canonical float.hex lists.
    """
    if type(source_identity) is not str or not source_identity.strip():
        raise ValueError('A nonempty caller-bound source identity is required')
    if type(roots) is not list:
        raise ValueError('Expected a list of roots')
    expected = {(c, v, m) for c in ('C1', 'C3') for v in range(9) for m in range(1, 11)}
    fields = {'condition', 'variant', 'main', 'budgetMillihours', 'firstLogical',
              'cdfA', 'cdfB', 'initialAsk', 'index'}
    keyed = {}
    for root in roots:
        if type(root) is not dict or set(root) != fields:
            raise ValueError('Unexpected root schema')
        c, v, m = root['condition'], root['variant'], root['main']
        if type(c) is not str or type(v) is not int or type(m) is not int:
            raise ValueError('Invalid root coordinates')
        key = c, v, m
        if key not in expected or key in keyed:
            raise ValueError('Foreign or duplicate root')
        if type(root['initialAsk']) is not int or root['initialAsk'] != 0 or type(root['index']) is not int or root['index'] != 500:
            raise ValueError('Every root must have a no-question half-share decision')
        keyed[key] = root
    if set(keyed) != expected:
        raise ValueError('Complete C1/C3 nine-by-ten roster required')

    schedules = []
    for condition in ('C1', 'C3'):
        for variant in range(9):
            p_rows, r_rows = [], []
            for main in range(1, 11):
                root = keyed[condition, variant, main]
                pa, pb = (producer.cdf_counts(root[k]) for k in ('cdfA', 'cdfB'))
                ra, rb = (reader.strict_counts(root[k]) for k in ('cdfA', 'cdfB'))
                if pa != ra or pb != rb:
                    raise ValueError('Independent finite-law counts disagree')
                args = (root['budgetMillihours'], root['firstLogical'], root['index'])
                p = producer.root_moments(pa, pb, *args)
                r = reader.root_moments(ra, rb, *args)
                if p != r:
                    raise ValueError('Independent root moments disagree')
                p_rows.append(p)
                r_rows.append(r)
            p, r = producer.schedule(p_rows), reader.schedule(r_rows)
            if p != r:
                raise ValueError('Independent schedule projections disagree')
            if p['status'] != 'defined' or Fraction(*map(int, p['denominator'])) <= 0 or p['slope'] != ['0', '1']:
                raise ValueError('Positive gap variance and exact zero slope required')
            schedules.append({'condition': condition, 'variant': variant, **p})
    digest = hashlib.sha256(json.dumps(roots, sort_keys=True, separators=(',', ':'),
                                      ensure_ascii=True, allow_nan=False).encode()).hexdigest()
    means = {}
    for condition in ('C1', 'C3'):
        value = sum((Fraction(*map(int, row['slope'])) for row in schedules
                     if row['condition'] == condition), Fraction()) / 9
        means[condition] = [str(value.numerator), str(value.denominator)]
    return {'schema': 'c13-high-price-zero-fresh-v1', 'sourceIdentity': source_identity,
            'inputSHA256': digest, 'conditionMeanSlopes': means,
            'historicalParityEstablished': False, 'inputProvenanceIndependentlyEstablished': False,
            'law': 'independent-recipient-finite-53-bit', 'price': 'rho_0.01',
            'rootMixture': 'equal-within-schedule', 'schedules': schedules}


def load_checked_source(config_path, policy_directory):
    """Build fresh roots from public sensitivity/check_trial outputs.

    Producer checkpoints must already exist. check_trial independently checks
    each and may create its independent checkpoint; this is potentially costly.
    The numeric law is a new runtime identity, not historical byte parity.
    """
    from . import high_price_population_inputs as numerical
    from . import paper_reproduction
    from . import personal_time_inputs as inputs
    from . import personal_time_sensitivity as sensitivity

    context = sensitivity.load_context(config_path)
    selection = inputs.selection([dict(zip(inputs.FIELDS, key)) for key in sorted(inputs.ORIGINAL)])
    roots, run, output = sensitivity.load_roots(context, selection, policy_directory)
    result, checked = [], []
    for root in roots:
        if inputs.coordinates(root)[0] not in ('C1', 'C3'):
            continue
        cfg = sensitivity.rate_config(context, root, 'rho_0.01')
        record = paper_reproduction.check_trial(context, root, cfg, run, 'rho_0.01', output)
        payload = record['payload']
        checked.append(inputs.digest(record))
        decision, state = payload['initialDecision'], payload['finalState']
        order = root['logicalToDisplayed']
        if (order not in (['A', 'B'], ['B', 'A']) or payload['endpointKind'] != 'expected_only' or
                state['queryIndex'] != 0 or state['budget'] != root['definition']['budgetMillihours'] or
                decision['action'] in ('ask_A', 'ask_B', 'random') or
                decision['stop']['index'] != 500 or payload['terminal']['intendedIndex'] != 500):
            raise ValueError('Checked source is not a no-question half-share decision')
        c, v, m = inputs.coordinates(root)
        cdfs = {logical: numerical.historical_member([float(x).hex() for x in root['initialLogs'][order.index(logical)]])
                for logical in ('A', 'B')}
        result.append({'condition': c, 'variant': v, 'main': m,
                       'budgetMillihours': root['definition']['budgetMillihours'],
                       'firstLogical': order[0], 'cdfA': cdfs['A'], 'cdfB': cdfs['B'],
                       'initialAsk': 0, 'index': 500})
    return result, {'runSHA256': inputs.digest(run), 'checkedRecordsSHA256': inputs.digest(checked),
                    'scope': 'fresh checked public source; not historical identity'}
