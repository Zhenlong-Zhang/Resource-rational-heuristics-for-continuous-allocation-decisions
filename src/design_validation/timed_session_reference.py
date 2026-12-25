"""Independent exact reader for valid finite session-model inputs."""
from fractions import Fraction as Q
from itertools import product
from math import prod


def validate(raw):
    def require(condition):
        if not condition:
            raise ValueError("invalid independent input")
    def rational(x):
        require(type(x) is str)
        try:
            return Q(x)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError("invalid independent input") from exc
    require(type(raw) is dict)
    require(rational(raw["tickSeconds"]) > 0)
    for key in ("sessionTicks", "setupTicks", "commonOverheadTicks"):
        require(type(raw[key]) is int and raw[key] >= 0)
    require(type(raw["maxPolicies"]) is int and raw["maxPolicies"] > 0)
    reward = raw["reward"]
    require(rational(reward["scale"]) > 0 and type(reward["unit"]) is str and bool(reward["unit"].strip()))
    rational(reward["baseline"]); rational(reward["completionBonus"])
    require(type(raw["contexts"]) is list and bool(raw["contexts"]))
    ids=[]; sizes=[]
    for context in raw["contexts"]:
        name=context["id"]; require(type(name) is str and name and name.strip()==name and name not in ids); ids.append(name)
        require(type(context["actions"]) is list and bool(context["actions"]))
        aids=[]
        for action in context["actions"]:
            key=action["id"]; require(type(key) is str and key and key.strip()==key and key!="__stop__" and key not in aids); aids.append(key)
            require(type(action["outcomes"]) is list and bool(action["outcomes"]))
            probabilities=[]
            for result in action["outcomes"]:
                prob=rational(result["probability"]); require(prob>=0); probabilities.append(prob)
                ticks=result["durationTicks"]; require(type(ticks) is int and ticks>=0 and ticks+raw["commonOverheadTicks"]>0); rational(result["rawOutcome"])
            require(sum(probabilities,Q(0))==1)
        sizes.append(len(aids))
    seq=raw["orderedSequence"]; require(type(seq) is list and all(type(k) is str and k in ids for k in seq))
    weights=raw["stationaryWeights"]; require(type(weights) is dict and set(weights)==set(ids))
    vals=[rational(v) for v in weights.values()]; require(all(v>0 for v in vals) and sum(vals,Q(0))==1)
    require(prod(sizes)<=raw["maxPolicies"])
    return prod(sizes)


def reference(raw):
    count = validate(raw)
    unit = Q(raw['tickSeconds'])
    h = max(0, raw['sessionTicks'] - raw['setupTicks'])
    ready = raw['setupTicks'] <= raw['sessionTicks']
    overhead = raw['commonOverheadTicks']
    scale = Q(raw['reward']['scale'])
    baseline = Q(raw['reward']['baseline'])
    bonus = Q(raw['reward']['completionBonus'])
    records = {c['id']: c['actions'] for c in raw['contexts']}
    weights = {k: Q(v) for k, v in raw['stationaryWeights'].items()}
    sequence = raw['orderedSequence']

    def outcomes(action):
        for outcome in action['outcomes']:
            yield (Q(outcome['probability']), outcome['durationTicks'] + overhead,
                   scale * (Q(outcome['rawOutcome']) - baseline) + bonus)

    def values(context, remaining, next_value):
        result = {'__stop__': Q(0)}
        for action in records[context]:
            result[action['id']] = sum((p * (points + next_value(remaining - duration))
                                        for p, duration, points in outcomes(action)
                                        if duration <= remaining), Q(0))
        top = max(result.values())
        return top, sorted(k for k, v in result.items() if v == top)

    # Explicit bottom-up state graph avoids a Python call-stack bound for
    # realistic session horizons; the fixture also checks a hand-expanded tree.
    after = [Q(0)] * (h + 1)
    ordered_first = []
    for context in reversed(sequence):
        before = []
        for remaining in range(h + 1):
            before.append(values(context, remaining, lambda t: after[t])[0])
        if context == sequence[0] and len(sequence) == 1:
            ordered_first = values(context, h, lambda t: after[t])[1]
        after = before
    ordered_result = after[h]
    if sequence:
        tail = [Q(0)] * (h + 1)
        for context in reversed(sequence[1:]):
            previous = tail
            tail = [values(context, remaining, lambda t: previous[t])[0]
                    for remaining in range(h + 1)]
        ordered_first = values(sequence[0], h, lambda t: tail[t])[1]
    table = []
    for remaining in range(h + 1):
        table.append(sum((weights[key] * values(key, remaining, lambda t: table[t])[0]
                          for key in records), Q(0)))
    iid_first = {key: values(key, h, lambda t: table[t])[1] for key in records}

    context_names = sorted(records)
    best = None
    policies = []
    for selected in product(*(records[name] for name in context_names)):
        reward = duration = Q(0)
        for name, action in zip(context_names, selected):
            for probability, ticks, points in outcomes(action):
                reward += weights[name] * probability * points
                duration += weights[name] * probability * ticks
        rate = reward / (duration * unit)
        identity = {name: action['id'] for name, action in zip(context_names, selected)}
        if best is None or rate > best:
            best, policies = rate, [identity]
        elif rate == best:
            policies.append(identity)
    policies.sort(key=lambda x: tuple(x[k] for k in context_names))
    return {'setupStatus': 'COMPLETE' if ready else 'NOT_AVAILABLE_SETUP_INCOMPLETE',
            'orderedValue': str(ordered_result),
            'orderedFirst': ordered_first if ready else None,
            'iidValue': str(table[h]),
            'iidFirst': iid_first if ready else None,
            'renewalRate': str(best), 'continuingPolicies': policies,
            'stopRate': str(max(Q(0), best)), 'stoppingIsOptimal': best <= 0, 'policyCount':count}


def verify(raw, candidate):
    expected = reference(raw)
    finite = candidate['orderedFinite']
    iid = candidate['iidFinite']
    rate = candidate['iidLongRun']
    names = sorted(c['id'] for c in raw['contexts'])
    policies = sorted(rate['bestContinuingPolicies'], key=lambda x: tuple(x[k] for k in names))
    if (candidate.get('status') != 'CANDIDATE_NOT_INDEPENDENTLY_RECEIVED' or
            candidate.get('scope') != 'exact finite declared menu and discrete ticks; no human timing or external rho' or
            rate['policiesEvaluated'] != expected['policyCount'] or candidate['setupStatus'] != expected['setupStatus'] or
            finite['expectedPoints'] != expected['orderedValue'] or
            finite['firstActions'] != expected['orderedFirst'] or
            iid['expectedPoints'] != expected['iidValue'] or
            iid['firstActionsByContext'] != expected['iidFirst'] or
            rate['continuingRenewalPointsPerSecond'] != expected['renewalRate'] or
            policies != expected['continuingPolicies'] or
            rate['optionalStopValuePerSecond'] != expected['stopRate'] or
            rate['stoppingIsOptimal'] != expected['stoppingIsOptimal']):
        raise ValueError('independent session mismatch')
    return {'status': 'SESSION_MATH_PENDING_OWNER', 'checks': expected,
            'scope': 'finite input and stationary renewal model only'}
