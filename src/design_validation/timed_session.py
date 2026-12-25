"""Exact finite-tick session model for an explicitly supplied finite menu.

This is a proposed model, not adopted task behavior. Numerical inputs are
exact rationals; no scientific example or empirical timing is embedded here.
"""
from fractions import Fraction
from itertools import product
from math import prod


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name, minimum):
    _require(type(value) is int and value >= minimum, name)
    return value


def _rational(value, name):
    _require(type(value) is str, name)
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(name) from exc


def _id(value, name):
    _require(type(value) is str and value and value.strip() == value, name)
    return value


def parse(document):
    """Validate the full joint distribution of reward and duration."""
    _require(type(document) is dict, 'document')
    tick = _rational(document['tickSeconds'], 'tickSeconds')
    _require(tick > 0, 'positive tickSeconds')
    horizon = _integer(document['sessionTicks'], 'sessionTicks', 0)
    setup = _integer(document['setupTicks'], 'setupTicks', 0)
    overhead = _integer(document['commonOverheadTicks'], 'commonOverheadTicks', 0)
    limit = _integer(document['maxPolicies'], 'maxPolicies', 1)
    reward = document['reward']
    scale = _rational(reward['scale'], 'reward scale')
    _require(scale > 0, 'positive reward scale')
    baseline = _rational(reward['baseline'], 'reward baseline')
    bonus = _rational(reward['completionBonus'], 'completion bonus')
    _require(type(reward['unit']) is str and reward['unit'].strip(), 'reward unit')
    contexts = {}
    _require(type(document['contexts']) is list and document['contexts'], 'contexts')
    for context in document['contexts']:
        key = _id(context['id'], 'context id')
        _require(key not in contexts, 'duplicate context')
        actions = {}
        _require(type(context['actions']) is list and context['actions'], 'actions')
        for action in context['actions']:
            action_id = _id(action['id'], 'action id')
            _require(action_id != '__stop__' and action_id not in actions, 'duplicate/reserved action')
            outcomes = []
            _require(type(action['outcomes']) is list and action['outcomes'], 'outcomes')
            for outcome in action['outcomes']:
                probability = _rational(outcome['probability'], 'probability')
                _require(probability >= 0, 'negative probability')
                duration = _integer(outcome['durationTicks'], 'durationTicks', 0) + overhead
                _require(duration > 0, 'zero-duration trial')
                raw = _rational(outcome['rawOutcome'], 'raw outcome')
                outcomes.append((probability, duration, scale * (raw - baseline) + bonus))
            _require(sum((p for p, _, _ in outcomes), Fraction()) == 1, 'probability normalization')
            actions[action_id] = tuple(outcomes)
        contexts[key] = actions
    sequence = document['orderedSequence']
    _require(type(sequence) is list and all(type(x) is str and x in contexts for x in sequence), 'ordered sequence')
    weights = document['stationaryWeights']
    _require(type(weights) is dict and set(weights) == set(contexts), 'stationary contexts')
    weights = {key: _rational(value, 'stationary weight') for key, value in weights.items()}
    _require(all(v > 0 for v in weights.values()) and sum(weights.values(), Fraction()) == 1, 'stationary normalization')
    count = prod(len(actions) for actions in contexts.values())
    _require(count <= limit, 'policy enumeration limit')
    return {'tick': tick, 'horizon': horizon, 'setup': setup, 'contexts': contexts,
            'sequence': sequence, 'weights': weights, 'policyCount': count,
            'rewardUnit': reward['unit']}


def _choices(actions, remaining, continuation):
    values = {'__stop__': Fraction()}
    for name, outcomes in actions.items():
        values[name] = sum((p * (points + continuation(remaining - duration))
                            for p, duration, points in outcomes if duration <= remaining), Fraction())
    best = max(values.values())
    return best, sorted(name for name, value in values.items() if value == best)


def solve(document):
    """Return exact rational results; do not impute missing or unmodeled time."""
    m = parse(document)
    hmax = max(0, m['horizon'] - m['setup'])
    contexts, sequence = m['contexts'], m['sequence']
    next_values = [Fraction()] * (hmax + 1)
    ordered_first = []
    for position in range(len(sequence) - 1, -1, -1):
        current, first = [], []
        for remaining in range(hmax + 1):
            value, choices = _choices(contexts[sequence[position]], remaining,
                                      lambda rest: next_values[rest])
            current.append(value)
            first.append(choices)
        next_values = current
        ordered_first = first
    ordered = next_values[hmax]
    ordered_actions = (ordered_first[hmax] if sequence else []) if m['setup'] <= m['horizon'] else None
    iid = [Fraction()] * (hmax + 1)
    iid_actions = {}
    for remaining in range(hmax + 1):
        per_context = {}
        for context, actions in contexts.items():
            per_context[context] = _choices(actions, remaining, lambda rest: iid[rest])
        iid[remaining] = sum((m['weights'][context] * item[0]
                              for context, item in per_context.items()), Fraction())
        if remaining == hmax:
            iid_actions = ({key: value[1] for key, value in per_context.items()} if m['setup'] <= m['horizon'] else None)
    keys = sorted(contexts)
    best_rate = None
    best_policies = []
    for values in product(*(sorted(contexts[key]) for key in keys)):
        expected_reward = Fraction()
        expected_ticks = Fraction()
        for context, action in zip(keys, values):
            for probability, duration, points in contexts[context][action]:
                expected_reward += m['weights'][context] * probability * points
                expected_ticks += m['weights'][context] * probability * duration
        _require(expected_ticks > 0, 'positive mean duration')
        rate = expected_reward / (expected_ticks * m['tick'])
        policy = dict(zip(keys, values))
        if best_rate is None or rate > best_rate:
            best_rate, best_policies = rate, [policy]
        elif rate == best_rate:
            best_policies.append(policy)
    return {'status': 'CANDIDATE_NOT_INDEPENDENTLY_RECEIVED',
            'setupStatus': 'COMPLETE' if m['setup'] <= m['horizon'] else 'NOT_AVAILABLE_SETUP_INCOMPLETE',
            'orderedFinite': {'expectedPoints': str(ordered), 'firstActions': ordered_actions},
            'iidFinite': {'expectedPoints': str(iid[hmax]), 'firstActionsByContext': iid_actions},
            'iidLongRun': {'continuingRenewalPointsPerSecond': str(best_rate),
                           'bestContinuingPolicies': best_policies,
                           'optionalStopValuePerSecond': str(max(Fraction(), best_rate)),
                           'stoppingIsOptimal': best_rate <= 0,
                           'policiesEvaluated': m['policyCount']},
            'scope': 'exact finite declared menu and discrete ticks; no human timing or external rho'}
