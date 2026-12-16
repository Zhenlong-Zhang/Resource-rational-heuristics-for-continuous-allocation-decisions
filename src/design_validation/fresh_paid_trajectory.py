"""Fresh paid-path endpoint with paired latent needs and independent replay.

This is a new runtime identity, not a replay or equality claim for any historical
epoch. The caller supplies a prepared root bundle, public configuration path and
two normalized logical-recipient latent log laws. Those laws are scientific
inputs, not inferred from the root or certified by this module.
"""
from __future__ import annotations

import copy
import hashlib
import json
from . import personal_time_policy as policy
from . import personal_time_inputs as inputs
from . import personal_time_sensitivity as sensitivity
from . import personal_time_sensitivity_streams as producer
from . import personal_time_sensitivity_reference as reader
from .bounded_task import TaskConfig
from .budget_horizon import BudgetTask, native_utility_table

DOMAIN = 'finite-tutoring/fresh-paid-trajectory/v1'
PRICES = {'rho_0': 0.0, 'rho_0.00001': 0.00001,
          'rho_0.0001': 0.0001, 'rho_0.001': 0.001,
          'rho_geometric_0.001_0.01': 0.0031622776601683794}
ALLOWED = {'C3': frozenset(PRICES),
           'C5': frozenset(('rho_0', 'rho_0.00001', 'rho_0.0001', 'rho_0.001',
                            'rho_geometric_0.001_0.01'))}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _terminal(cfg, ctx, state, stop, price, canonical, np):
    action = stop['action']
    event = None
    if action == 'random':
        snapshot = copy.deepcopy(cfg)
        snapshot['state'] = {'budget': state['budget'],
                             'logs': [[float.fromhex(x) for x in row] for row in state['logHex']]}
        key = {'domain': DOMAIN + '/terminal', 'run': ctx['run'], 'price': price,
               'identity': ctx['identity'], 'candidate': canonical(snapshot)}
        raw = json.dumps(key, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        digest = hashlib.sha256(raw).hexdigest()
        u = float(np.random.Generator(np.random.PCG64(int(digest, 16))).random())
        total, index = 0., len(cfg['random']['probabilities']) - 1
        for i, probability in enumerate(cfg['random']['probabilities']):
            total += probability
            if total > u:
                index = i
                break
        event = {'keySHA256': digest, 'uniformHex': u.hex(), 'index': index}
    else:
        index = stop['index']
    _require(type(index) is int and 0 <= index <= 1000, 'terminal index outside grid')
    return {'action': action, 'index': index, 'randomEvent': event}


def _terminal_reference(cfg, ctx, state, stop, price, key_value, np):
    action = stop['action']
    draw = None
    if action == 'random':
        candidate = copy.deepcopy(cfg)
        candidate['state'] = dict(budget=state['budget'],
                                  logs=[[float.fromhex(v) for v in side] for side in state['logHex']])
        key = dict(domain=DOMAIN + '/terminal', run=ctx['run'], price=price,
                   identity=ctx['identity'], candidate=key_value(candidate))
        encoded = json.dumps(key, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        uniform = float(np.random.Generator(np.random.PCG64(int(digest, 16))).random())
        cumulative = 0.
        index = len(cfg['random']['probabilities']) - 1
        for position, weight in enumerate(cfg['random']['probabilities']):
            cumulative += weight
            if uniform < cumulative:
                index = position
                break
        draw = dict(keySHA256=digest, uniformHex=uniform.hex(), index=index)
    else:
        index = stop['index']
    _require(type(index) is int and 0 <= index <= 1000, 'independent terminal index outside grid')
    return dict(action=action, index=index, randomEvent=draw)


def _context(kernel, cfg, coordinates, run_id):
    identity = kernel.stable_identity(cfg, coordinates['seed'], coordinates['populationId'],
                                      coordinates['condition'], coordinates['variant'],
                                      coordinates['replicate'], coordinates['main'])
    return {'identity': identity, 'run': run_id,
            'bindings': {'populationId': coordinates['populationId'],
                         'randomizationGroup': DOMAIN + '/private/' + run_id}}


def _initial(root):
    return {'budget': root['definition']['budgetMillihours'],
            'logHex': [[float(x).hex() for x in row] for row in root['initialLogs']],
            'counts': [0, 0], 'queryIndex': 0, 'searchSecondsHex': (0.).hex()}


def _producer_path(kernel, task, cfg, root, coordinates, run_id, price, pair, terminal):
    ctx = _context(kernel, cfg, coordinates, run_id)
    mapping = root['logicalToDisplayed']
    needs = copy.deepcopy(pair)
    _require(all(needs[s]['key'] == kernel.make_key(ctx, s, 'latent', 0) for s in ('A', 'B')),
             'latent key/config mismatch')
    state, events = _initial(root), [('latent', copy.deepcopy(needs))]
    while True:
        decision = kernel.decision(cfg, task, state)
        events.append(('decision', copy.deepcopy(decision)))
        if decision['action'] not in ('ask_A', 'ask_B'):
            _require(decision['action'] == decision['stop']['action'], 'terminal decision mismatch')
            end = terminal(cfg, ctx, state, decision['stop'], price, kernel.canonical)
            events.append(('terminal', end))
            return state, needs, events
        _require(state['queryIndex'] < task.config.max_assessments, 'paid horizon exceeded')
        slot = 0 if decision['action'] == 'ask_A' else 1
        logical = mapping[slot]
        key = kernel.make_key(ctx, logical, 'report', state['counts'][slot])
        draw = kernel.stream_draw(key, task.log_likelihood[needs[logical]['category'] - 1])
        transition = kernel.paid_value(cfg, task, state, decision, draw)
        _require(transition['after']['queryIndex'] == state['queryIndex'] + 1 and
                 transition['after']['budget'] == state['budget'] - task.config.cost_millihours and
                 transition['after']['budget'] >= 0, 'invalid paid transition')
        events.extend((('report', draw), ('paid', transition)))
        state = transition['after']


def _reader_path(kernel, task, cfg, root, coordinates, run_id, price, pair, terminal):
    ctx = _context(kernel, cfg, coordinates, run_id)
    latent = copy.deepcopy(pair)
    _require(all(latent[s]['key'] == kernel.make_key(ctx, s, 'latent', 0) for s in ('A', 'B')),
             'independent latent key/config mismatch')
    state, events = _initial(root), [('latent', copy.deepcopy(latent))]
    while True:
        choice = kernel.decision(cfg, task, state)
        events.append(('decision', copy.deepcopy(choice)))
        if choice['action'] not in ('ask_A', 'ask_B'):
            _require(choice['action'] == choice['stop']['action'], 'independent terminal decision mismatch')
            end = terminal(cfg, ctx, state, choice['stop'], price, kernel.key_value)
            events.append(('terminal', end))
            return state, latent, events
        _require(state['queryIndex'] < task.config.max_assessments, 'independent paid horizon exceeded')
        slot = 0 if choice['action'] == 'ask_A' else 1
        side = root['logicalToDisplayed'][slot]
        key = kernel.make_key(ctx, side, 'report', state['counts'][slot])
        draw = kernel.stream_draw(key, task.log_likelihood[latent[side]['category'] - 1])
        step = kernel.paid_value(cfg, task, state, choice, draw)
        _require(step['after']['queryIndex'] == state['queryIndex'] + 1 and
                 step['after']['budget'] == state['budget'] - task.config.cost_millihours and
                 step['after']['budget'] >= 0, 'independent invalid paid transition')
        events.append(('report', draw))
        events.append(('paid', step))
        state = step['after']


def run_group(prepared_roots, config_path, coordinates, run_id, latent_log_laws):
    """Run the complete supported price group for one validated public root.

    The actual supplied latent laws are content-bound, not authenticated as
    historical laws. The public loaders authenticate the root and configuration.
    """
    _require(type(run_id) is str and bool(run_id.strip()), 'explicit run ID required')
    _require(type(coordinates) is dict and set(coordinates) ==
             {'seed', 'populationId', 'condition', 'variant', 'replicate', 'main'}, 'coordinate schema')
    c = coordinates
    _require(c['condition'] in ALLOWED, 'unsupported condition')
    _require(type(c['seed']) is int and c['seed'] >= 0 and type(c['variant']) is int and 0 <= c['variant'] <= 8
             and type(c['replicate']) is int and 1 <= c['replicate'] <= 10
             and type(c['main']) is int and 1 <= c['main'] <= 10
             and type(c['populationId']) is str and bool(c['populationId']), 'invalid coordinates')
    _require(type(latent_log_laws) is dict and set(latent_log_laws) == {'A', 'B'}, 'two logical laws required')
    laws = copy.deepcopy(latent_log_laws)
    _require(all(type(laws[s]) is list and len(laws[s]) == 100 for s in ('A', 'B')),
             'two explicit 100-point latent laws required')
    context = sensitivity.load_context(config_path)
    selection = [{'conditionId': c['condition'], 'scheduleVariant': c['variant'], 'mainIndex': c['main']}]
    roots = inputs.validate_roots(copy.deepcopy(prepared_roots), selection, context['reference'])
    _require(len(roots) == 1, 'exactly one admitted root required')
    root = roots[0]
    base = inputs.make_config(root, context['reference'])
    configs = {}
    for price, rate in sensitivity.RATES:
        if price not in ALLOWED[c['condition']]:
            continue
        cfg = sensitivity.rate_config(context, root, price)
        expected = copy.deepcopy(base)
        expected['valuation'] = {'rhoGPAperSecond': rate, 'description': sensitivity.DESCRIPTION}
        _require(producer.canonical(cfg) == producer.canonical(expected),
                 'rate configuration differs from root-derived config')
        policy.validate(cfg)
        _require(cfg['task']['condition_id'] == c['condition'] and cfg['task']['allocation_denominator'] == 1000
                 and cfg['pathReports'] == [] and cfg['state']['budget'] == cfg['task']['total_millihours']
                 and cfg['state']['logs'] == root['initialLogs']
                 and root['definition']['budgetMillihours'] == cfg['task']['total_millihours'],
                 'root/task/config mismatch')
        configs[price] = cfg
    _require(set(configs) == ALLOWED[c['condition']], 'incomplete price group')
    binding = {'rootScientificSHA256': inputs.scientific_digest(root),
               'rootContentSHA256': hashlib.sha256(producer.payload(producer.canonical(root))).hexdigest(),
               'referenceInputsSHA256': copy.deepcopy(context['inputFileSHA256']),
               'latentLawsSHA256': hashlib.sha256(producer.payload(producer.canonical(laws))).hexdigest(),
               'configSHA256': {price: hashlib.sha256(producer.payload(producer.canonical(cfg))).hexdigest()
                                for price, cfg in configs.items()}}
    domain_run = inputs.digest({'runId': run_id, 'binding': binding})
    first = next(iter(configs.values()))
    pctx = _context(producer, first, c, domain_run)
    rctx = _context(reader, first, c, domain_run)
    pair_p = {s: producer.stream_draw(producer.make_key(pctx, s, 'latent', 0), laws[s]) for s in ('A', 'B')}
    pair_r = {s: reader.stream_draw(reader.make_key(rctx, s, 'latent', 0), laws[s]) for s in ('A', 'B')}
    _require(pair_p == pair_r, 'independent latent pair mismatch')
    endpoints = [_run_admitted(root, cfg, c, domain_run, price, pair_p, pair_r)
                 for price, cfg in configs.items()]
    if c['condition'] == 'C5':
        for endpoint in endpoints:
            if endpoint['price'] == 'rho_0.001':
                endpoint['policyIdentity'] = 'current-source-not-historical-or-adopted-saved-policy'
    return {'schema': DOMAIN + '/group', 'binding': binding, 'runId': run_id,
            'derivedRunDomainSHA256': domain_run, 'historicalEqualityClaim': False, 'endpoints': endpoints}


def _run_admitted(root, cfg, c, run_id, price, pair_p, pair_r):
    task = BudgetTask(TaskConfig(**cfg['task']))
    def terminal(config, context, state, stop, label, canonical):
        return _terminal(config, context, state, stop, label, canonical, policy.np)
    def reference_terminal(config, context, state, stop, label, canonical):
        return _terminal_reference(config, context, state, stop, label, canonical, reader.np)
    p = _producer_path(producer, task, cfg, root, c, run_id, price, pair_p, terminal)
    r = _reader_path(reader, task, cfg, root, c, run_id, price, pair_r, reference_terminal)
    _require(p == r, 'independent trajectory replay mismatch')
    state, latent, events = p
    needs = [latent[x]['category'] for x in root['logicalToDisplayed']]
    index = events[-1][1]['index']
    stop = events[-2][1]['stop']
    task_config = task.config
    table = native_utility_table(state['budget'], 1000, task_config.alpha, task_config.loss_multiplier)
    realized = (2 * task_config.gpa_baseline + task_config.gpa_scale *
                float(table[index, needs[0] - 1] + table[1000 - index, needs[1] - 1]))
    total_seconds = float.fromhex(state['searchSecondsHex']) + stop['seconds']
    available, tie = state['budget'] > 0, needs[0] == needs[1]
    return {'schema': DOMAIN, 'runId': run_id, 'coordinates': copy.deepcopy(c), 'price': price,
            'historicalEqualityClaim': False, 'initialBudgetMillihours': cfg['task']['total_millihours'],
            'remainingBudgetMillihours': state['budget'], 'logicalToDisplayed': list(root['logicalToDisplayed']),
            'latentDisplayed': needs, 'paidCount': state['queryIndex'], 'counts': state['counts'],
            'searchSeconds': float.fromhex(state['searchSecondsHex']), 'terminal': events[-1][1],
            'terminalSeconds': stop['seconds'],
            'totalPersonalSeconds': total_seconds,
            'expectedCombinedGPA': stop['expectedCombinedGPA'],
            'expectedNetObjective': stop['objective'] - PRICES[price] * float.fromhex(state['searchSecondsHex']),
            'realizedCombinedGPA': realized,
            'realizedNetObjective': realized - PRICES[price] * total_seconds,
            'status': 'unavailable' if not available else 'tie' if tie else 'eligible',
            'higherNeedShareNumerator': None if tie or not available else index if needs[0] > needs[1] else 1000-index,
            'higherNeedShareDenominator': None if tie or not available else 1000,
            'verification': 'independent-trajectory-replay-shared-task-and-terminal-utility-arithmetic'}
