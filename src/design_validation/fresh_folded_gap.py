"""A narrowly scoped fresh fixed-law endpoint member for folded gap analysis.

The fixed C5 first-displayed rule is not a reconstruction of saved trajectories.
Other condition-price combinations are deliberately unsupported.
"""
import hashlib
import platform
import re
from fractions import Fraction

import numpy as np

from . import (c5_public_streams, figure4_folds, figure4_folds_reference,
               personal_time_inputs, personal_time_sensitivity_reference,
               personal_time_sensitivity_streams)
from .bounded_task import normalize_log_weights
from .bounded_task import TaskConfig
from . import budget_horizon, personal_time_reproduction, personal_time_sensitivity

CONDITION = 'C5'
PRICE = 'rho_0.01'
PRICES = tuple(label for label, _ in personal_time_sensitivity.RATES)
EPOCH = 'fresh_C5_fixed_53bit_first_display_not_historical'
DOMAIN = 'finite-tutoring/fresh-folded-gap-c5/v1/'
EQUAL_DOMAIN = 'finite-tutoring/fresh-folded-gap-noask/v1/'


def _fresh_points(roots, latent, replicate, variant, run_id, seed):
    points = []
    for main in range(1, 11):
        root = roots[variant * 10 + main - 1]
        if root['rootKey'] != ['C5', variant, main] or root['logicalToDisplayed'] not in (['A', 'B'], ['B', 'A']):
            raise ValueError('Invalid fixed root or display order')
        logical = {}
        for side_index, side in enumerate(('A', 'B')):
            context = {'identity': {'seed': seed, 'conditionId': 'C5', 'variant': variant,
                                    'replicateId': replicate, 'mainIndex': main},
                       'bindings': {'populationId': c5_public_streams.POPULATION,
                                    'randomizationGroup': DOMAIN + run_id}}
            key = personal_time_sensitivity_streams.make_key(context, side, 'latent', 0)
            digest = hashlib.sha256(personal_time_sensitivity_streams.payload(key)).hexdigest()
            uniform = float(np.random.Generator(np.random.PCG64(int(digest[:32], 16))).random())
            draw = int(uniform * c5_public_streams.GRID)
            counts = latent.roots[variant * 10 + main - 1][side_index][0]
            law = {'denominator': c5_public_streams.GRID, 'counts': counts}
            category = c5_public_streams.accepted_index(law, draw)
            cumulative = 0
            independent = None
            for i, count in enumerate(counts, 1):
                cumulative += count
                if independent is None and draw < cumulative:
                    independent = i
            if independent != category or cumulative != c5_public_streams.GRID:
                raise ValueError('Independent finite-law traversal differs')
            logical[side] = category
        order = root['logicalToDisplayed']
        points.append((logical[order[0]], logical[order[1]], root['config']['task']['total_millihours']))
    return points


def generate_first_display(roots, latent, start, run_id, seed, *, point_source=None):
    """Build nine 100-input schedules from ten consecutive fixed-law replicates."""
    if type(start) is not int or not 2 <= start <= 1831:
        raise ValueError('Expected ten consecutive repetitions within 2:1840')
    if type(run_id) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', run_id):
        raise ValueError('Expected a nonempty portable run identifier')
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('Expected a nonnegative 63-bit seed')
    if type(roots) is not list or len(roots) != 90:
        raise ValueError('Expected ninety fixed C5 roots')
    source = _fresh_points if point_source is None else point_source
    replicates = list(range(start, start + 10))
    schedules, producer_folds, reader_folds = [], [], []
    for variant in range(9):
        rows = []
        for rep in replicates:
            points = source(roots, latent, rep, variant, run_id, seed)
            if type(points) is not list or len(points) != 10:
                raise ValueError('Expected exactly ten root points')
            for main, point in enumerate(points, 1):
                if (type(point) not in (tuple, list) or len(point) != 3 or
                        any(type(x) is not int for x in point)):
                    raise ValueError('Invalid generated point')
                first, second, budget = point
                if not 1 <= first <= 100 or not 1 <= second <= 100 or budget <= 0:
                    raise ValueError('Invalid generated needs or initial budget')
                tie = first == second
                root = roots[variant * 10 + main - 1]
                if root['rootKey'] != ['C5', variant, main] or root['logicalToDisplayed'] not in (['A', 'B'], ['B', 'A']):
                    raise ValueError('Invalid root order or mapping')
                rows.append({'condition': CONDITION, 'price': PRICE, 'epoch': EPOCH,
                             'variant': variant, 'main': main, 'replicateId': rep,
                             'rootSHA256': root['rootSHA256'], 'logicalToDisplayed': root['logicalToDisplayed'],
                             'latentDisplayed': [first, second], 'initialBudget': budget,
                             'nonTie': not tie, 'status': 'exact_tie' if tie else 'complete',
                             'reason': 'equal_true_needs' if tie else None,
                             'higherNeedShare': None if tie else [str(int(first > second)), '1']})
        producer = figure4_folds.compute_fold(rows, variant, 0, PRICE, replicates=replicates)
        reader = figure4_folds_reference.read_fold(rows, variant=variant, block=0, price=PRICE,
                                                   replicates=replicates)
        if (producer['slope'] != reader['slope'] or producer['nBeforeTies'] != reader['beforeTies'] or
                producer['nAfterTies'] != reader['nonTies'] or producer['tieIDs'] != reader['ties'] or
                producer['rank'] != reader['rank'] or producer['reason'] != reader['reason'] or
                producer['defined'] != (reader['status'] == 'defined')):
            raise ValueError('Independent schedule fits differ')
        producer_folds.append(producer)
        reader_folds.append(reader)
        schedules.append({'variant': variant, 'block': 0, 'replicates': replicates, 'rows': rows})
    summary = figure4_folds.reduce_schedules(producer_folds)
    if summary != figure4_folds_reference.read_schedules(reader_folds):
        raise ValueError('Independent nine-schedule reductions differ')
    return {'schema': 'fresh-folded-gap-fragment-v1', 'condition': CONDITION,
            'price': PRICE, 'epoch': EPOCH, 'schedules': schedules, 'folds': producer_folds, 'summary': summary,
            'historicalEquivalence': False,
            'randomization': {'group': DOMAIN + run_id, 'seed': seed, 'populationId': c5_public_streams.POPULATION,
                              'streamVersion': personal_time_sensitivity_streams.STREAM, 'generator': 'NumPy PCG64'},
            'runtime': {'python': platform.python_version(), 'numpy': np.__version__,
                        'machine': platform.machine()},
            'checkScope': 'independent finite-count traversal and fold arithmetic; shared root and random generator',
            'scope': 'fixed C5 53-bit latent law and first-displayed no-question allocation only'}


def derive_noask_actions(context, roots, price=PRICE):
    """Recompute both initial decision implementations and require deterministic stop."""
    records = []
    runtime = personal_time_sensitivity.runtime_identity()
    for root in roots:
        cfg = personal_time_sensitivity.rate_config(context, root, price)
        task = budget_horizon.BudgetTask(TaskConfig(**cfg['task']))
        state = {'budget': root['definition']['budgetMillihours'],
                 'logHex': [[float(x).hex() for x in row] for row in root['initialLogs']],
                 'counts': [0, 0], 'queryIndex': 0, 'searchSecondsHex': (0.).hex()}
        left = personal_time_sensitivity_streams.decision(cfg, task, state)
        right = personal_time_sensitivity_reference.decision(cfg, task, state)
        personal_time_reproduction.compare(left, right)
        if not personal_time_reproduction.is_initial_stop(left):
            raise ValueError('Current root is not a deterministic initial stop')
        index = left['stop']['index']
        if type(index) is not int or not 0 <= index <= 1000:
            raise ValueError('Invalid terminal grid index')
        records.append({'rootSHA256': personal_time_inputs.digest(root),
                        'configSHA256': personal_time_inputs.digest(cfg), 'index': index})
        budget_horizon.native_utility_table.cache_clear()
        budget_horizon.native_perfect_information.cache_clear()
    return {'records': records, 'runtime': runtime,
            'comparison': 'public producer/reference decision comparison, float tolerance 1e-10',
            'historicalEquivalence': False}


def generate_fixed_equal(roots, condition, start, run_id, seed, *, price=PRICE, actions=None):
    """Generate fresh no-question endpoints; C1/C3 use specified equal splits."""
    if (condition not in ('C1', 'C2', 'C3', 'C4') or price not in PRICES or
            (condition == 'C3' and price != PRICE) or type(start) is not int or not 1 <= start <= 2**31 - 10):
        raise ValueError('Unsupported no-question member or repetition range')
    if type(run_id) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', run_id):
        raise ValueError('Expected a nonempty portable run identifier')
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('Expected a nonnegative 63-bit seed')
    if type(roots) is not list or len(roots) != 90:
        raise ValueError('Expected ninety prepared roots')
    if actions is None and condition in ('C1', 'C3') and price == PRICE:
        actions = [500] * 90
    if type(actions) is not list or len(actions) != 90 or any(type(j) is not int or not 0 <= j <= 1000 for j in actions):
        raise ValueError('Ninety validated deterministic stop indices are required')
    if condition in ('C1', 'C3') and price == PRICE and any(j != 500 for j in actions):
        raise ValueError('The fixed-equal member requires equal splits')
    epoch = ('fresh_binary64_root_prior_fixed_equal_not_historical' if condition in ('C1', 'C3') and price == PRICE else
             'fresh_binary64_root_prior_initial_stop_not_historical')
    reps = list(range(start, start + 10))
    schedules, left, right = [], [], []
    for variant in range(9):
        rows = []
        for replicate in reps:
            for main in range(1, 11):
                root = roots[10 * variant + main - 1]
                if (personal_time_inputs.coordinates(root) != (condition, variant, main) or
                        root['logicalToDisplayed'] not in (['A', 'B'], ['B', 'A'])):
                    raise ValueError('Prepared root identity or displayed order differs')
                budget = root['definition']['budgetMillihours']
                if type(budget) is not int or budget <= 0 or len(root['initialLogs']) != 2:
                    raise ValueError('Invalid root budget or initial beliefs')
                needs = []
                for slot, logical in enumerate(root['logicalToDisplayed']):
                    context = {'identity': {'seed': seed, 'conditionId': condition, 'variant': variant,
                                            'replicateId': replicate, 'mainIndex': main},
                               'bindings': {'populationId': c5_public_streams.POPULATION,
                                            'randomizationGroup': EQUAL_DOMAIN + run_id}}
                    key = personal_time_sensitivity_streams.make_key(context, logical, 'latent', 0)
                    if key != personal_time_sensitivity_reference.make_key(context, logical, 'latent', 0):
                        raise ValueError('Independent key construction differs')
                    law = normalize_log_weights(np.asarray(root['initialLogs'][slot], dtype=float))
                    event = personal_time_sensitivity_streams.stream_draw(key, law)
                    if event != personal_time_sensitivity_reference.stream_draw(key, law):
                        raise ValueError('Independent latent traversal differs')
                    needs.append(event['category'])
                tie = needs[0] == needs[1]
                index = actions[10 * variant + main - 1]
                amount = index if needs[0] > needs[1] else 1000 - index
                share = Fraction(amount, 1000)
                rows.append({'condition': condition, 'price': price, 'epoch': epoch, 'variant': variant,
                             'main': main, 'replicateId': replicate,
                             'rootSHA256': personal_time_inputs.digest(root),
                             'logicalToDisplayed': root['logicalToDisplayed'],
                             'latentDisplayed': needs, 'initialBudget': budget, 'nonTie': not tie,
                             'status': 'exact_tie' if tie else 'complete',
                             'reason': 'equal_true_needs' if tie else None,
                             'higherNeedShare': None if tie else [str(share.numerator), str(share.denominator)]})
        a = figure4_folds.compute_fold(rows, variant, 0, price, replicates=reps)
        b = figure4_folds_reference.read_fold(rows, variant=variant, block=0, price=price, replicates=reps)
        if (a['slope'] != b['slope'] or a['nBeforeTies'] != b['beforeTies'] or
                a['nAfterTies'] != b['nonTies'] or a['tieIDs'] != b['ties'] or a['rank'] != b['rank'] or
                a['reason'] != b['reason'] or a['defined'] != (b['status'] == 'defined')):
            raise ValueError('Independent fold fits differ')
        left.append(a); right.append(b)
        schedules.append({'variant': variant, 'block': 0, 'replicates': reps, 'rows': rows})
    summary = figure4_folds.reduce_schedules(left)
    if summary != figure4_folds_reference.read_schedules(right):
        raise ValueError('Independent nine-schedule reductions differ')
    return {'schema': 'fresh-folded-gap-fragment-v1', 'condition': condition, 'price': price,
            'epoch': epoch, 'schedules': schedules, 'folds': left, 'summary': summary,
            'historicalEquivalence': False,
            'randomization': {'group': EQUAL_DOMAIN + run_id, 'seed': seed,
                              'populationId': c5_public_streams.POPULATION,
                              'streamVersion': personal_time_sensitivity_streams.STREAM, 'generator': 'NumPy PCG64'},
            'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'machine': platform.machine()},
            'checkScope': 'independent key and latent traversal and fold arithmetic; shared normalization and NumPy generator',
            'scope': ('fixed equal split using prepared root priors; not adaptive policy discovery' if condition in ('C1', 'C3') and price == PRICE else
                      'caller-supplied stop indices; this function does not authenticate the decisions')}
