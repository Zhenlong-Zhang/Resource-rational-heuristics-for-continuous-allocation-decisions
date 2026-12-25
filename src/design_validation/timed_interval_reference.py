"""Independent directed reader for valid mean-only continuing-rate inputs."""
from fractions import Fraction as Q


def verify(raw, candidate):
    def rational(x):
        if type(x) is not str: raise ValueError('invalid rational')
        try: return Q(x)
        except (ValueError, ZeroDivisionError) as e: raise ValueError('invalid rational') from e
    def interval(x):
        if type(x) is not list or len(x)!=2: raise ValueError('invalid interval')
        return tuple(map(rational,x))
    scale = rational(raw['reward']['scale'])
    baseline = rational(raw['reward']['baseline'])
    bonus = rational(raw['reward']['completionBonus'])
    overhead = rational(raw['commonOverheadSeconds'])
    roster = raw['procedures']
    cases = raw['contexts']
    if (scale <= 0 or overhead < 0 or type(raw['reward']['unit']) is not str or not raw['reward']['unit'].strip() or type(cases) is not list or not cases or type(roster) is not list or not roster or not all(type(x) is str and x for x in roster) or len(set(roster)) != len(roster) or not all(type(c['id']) is str and c['id'] for c in cases) or len({c['id'] for c in cases}) != len(cases)):
        raise ValueError('invalid rate inputs')
    weights = [rational(x['weight']) for x in cases]
    if any(w <= 0 for w in weights) or sum(weights,Q()) != 1:
        raise ValueError('invalid weights')
    scores = {}
    for card in roster:
        missing = [c['id'] for c in cases if not isinstance(c['procedures'].get(card), dict) or c['procedures'][card].get('status') != 'COMPLETE_CONDITIONAL']
        if missing:
            scores[card]={'status':'UNKNOWN','missingContexts':missing}
            continue
        v=[];t=[]
        for c in cases:
            item=c['procedures'][card]
            lo,hi=interval(item['meanRawOutcome']);a,b=interval(item['meanDurationSeconds'])
            if lo>hi or a<0 or a>b:
                raise ValueError('invalid rate interval')
            v.append((scale*(lo-baseline)+bonus,scale*(hi-baseline)+bonus))
            t.append((a+overhead,b+overhead))
        n=[sum((w*x[i] for w,x in zip(weights,v)),Q()) for i in (0,1)]
        d=[sum((w*x[i] for w,x in zip(weights,t)),Q()) for i in (0,1)]
        if d[0]<=0:
            scores[card]={'status':'UNKNOWN_POSITIVE_DURATION_NOT_ESTABLISHED'}
            continue
        fractions=sorted((n[i]/d[j] for i in (0,1) for j in (0,1)))
        scores[card]={'status':'CONDITIONAL_BOUND','pointsPerSecond':[str(fractions[0]),str(fractions[-1])],
                      'meanPoints':list(map(str,n)),'meanSeconds':list(map(str,d))}
    winner=None
    if len(roster)>=2 and all(scores[x]['status']=='CONDITIONAL_BOUND' for x in roster):
        for card in roster:
            if all(card==other or Q(scores[card]['pointsPerSecond'][0]) > Q(scores[other]['pointsPerSecond'][1]) for other in roster):
                if winner is not None:raise ValueError('multiple strict winners')
                winner=card
    status='INSUFFICIENT_PROCEDURES' if len(roster)<2 else ('CONDITIONAL_STRICT_CONTINUING_WINNER' if winner else 'UNKNOWN_OR_TIE')
    if (candidate.get('status')!='CANDIDATE_NOT_INDEPENDENTLY_RECEIVED' or
            candidate.get('scope')!='stationary continuing renewal rates under supplied source-conditional mean bounds; no human timing' or
            candidate['procedures']!=scores or candidate['strictContinuingWinner']!=winner or
            candidate['winnerStatus']!=status or candidate['finiteDeadline']!='UNKNOWN_JOINT_LAW_REQUIRED'):
        raise ValueError('independent rate mismatch')
    return {'status':'RATE_MATH_PENDING_OWNER','procedures':len(roster),
            'scope':'finite source-conditional mean intervals; no deadline claim'}
