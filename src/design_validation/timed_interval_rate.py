"""Conservative renewal-rate bounds from supplied per-context mean intervals.

Does not infer finite-deadline values, a timing law, accepted source status,
or human rates. Inputs require separate source binding and independent review.
"""
from fractions import Fraction as F


def _require(value, why):
    if not value:
        raise ValueError(why)


def _q(x):
    _require(type(x) is str, 'rational string')
    try:
        return F(x)
    except (ValueError, ZeroDivisionError) as e:
        raise ValueError('rational string') from e


def _interval(x):
    _require(type(x) is list and len(x) == 2, 'interval')
    lo, hi = map(_q, x)
    _require(lo <= hi, 'interval order')
    return lo, hi


def _quotient(numerator, denominator):
    lo, hi = numerator
    a, b = denominator
    _require(a > 0 and a <= b, 'positive denominator')
    endpoints = (lo/a, lo/b, hi/a, hi/b)
    return min(endpoints), max(endpoints)


def bounds(document):
    scale = _q(document['reward']['scale'])
    baseline = _q(document['reward']['baseline'])
    bonus = _q(document['reward']['completionBonus'])
    overhead = _q(document['commonOverheadSeconds'])
    _require(scale > 0 and overhead >= 0, 'reward/overhead')
    _require(type(document['reward']['unit']) is str and document['reward']['unit'].strip(), 'unit')
    contexts = document['contexts']
    _require(type(contexts) is list and contexts, 'contexts')
    names, weights = set(), []
    for context in contexts:
        name = context['id']
        _require(type(name) is str and name and name not in names, 'context id')
        names.add(name)
        weight = _q(context['weight'])
        _require(weight > 0, 'positive weight')
        weights.append(weight)
    _require(sum(weights, F(0)) == 1, 'weight normalization')
    roster = document['procedures']
    _require(type(roster) is list and roster and all(type(x) is str and x for x in roster) and len(set(roster)) == len(roster), 'procedure roster')
    output = {}
    for card in roster:
        nlo = nhi = dlo = dhi = F(0)
        missing = []
        for context, weight in zip(contexts, weights):
            item = context['procedures'].get(card)
            if item is None or item.get('status') != 'COMPLETE_CONDITIONAL':
                missing.append(context['id'])
                continue
            glo, ghi = _interval(item['meanRawOutcome'])
            tlo, thi = _interval(item['meanDurationSeconds'])
            _require(tlo >= 0, 'nonnegative duration')
            nlo += weight * (scale * (glo-baseline) + bonus)
            nhi += weight * (scale * (ghi-baseline) + bonus)
            dlo += weight * (tlo + overhead)
            dhi += weight * (thi + overhead)
        if missing:
            output[card] = {'status':'UNKNOWN', 'missingContexts':missing}
            continue
        if dlo <= 0:
            output[card] = {'status':'UNKNOWN_POSITIVE_DURATION_NOT_ESTABLISHED'}
            continue
        lo, hi = _quotient((nlo,nhi), (dlo,dhi))
        output[card] = {'status':'CONDITIONAL_BOUND', 'pointsPerSecond':[str(lo),str(hi)],
                        'meanPoints':[str(nlo),str(nhi)], 'meanSeconds':[str(dlo),str(dhi)]}
    winners = []
    if len(roster) >= 2 and all(x['status']=='CONDITIONAL_BOUND' for x in output.values()):
        for card in roster:
            lo = F(output[card]['pointsPerSecond'][0])
            if all(card == other or lo > F(output[other]['pointsPerSecond'][1]) for other in roster):
                winners.append(card)
    return {'status':'CANDIDATE_NOT_INDEPENDENTLY_RECEIVED', 'procedures':output,
            'strictContinuingWinner':winners[0] if len(winners)==1 else None,
            'winnerStatus':('INSUFFICIENT_PROCEDURES' if len(roster)<2 else 'CONDITIONAL_STRICT_CONTINUING_WINNER' if len(winners)==1 else 'UNKNOWN_OR_TIE'),
            'finiteDeadline':'UNKNOWN_JOINT_LAW_REQUIRED',
            'scope':'stationary continuing renewal rates under supplied source-conditional mean bounds; no human timing'}
