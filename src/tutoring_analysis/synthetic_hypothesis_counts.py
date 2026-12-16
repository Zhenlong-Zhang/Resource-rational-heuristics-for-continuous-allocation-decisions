"""Prospective synthetic count analysis; never accepts participant records."""
from fractions import Fraction as F
from . import synthetic_count_math as ref

CONDITIONS = ('C1', 'C2', 'C3', 'C4', 'C5')
CARDS = ('E', 'G', 'H', 'L', 'Q', 'N')

def run(data):
    ref.require(set(data) == {'schema','origin','targets','counts','paired','flow'}, 'unexpected fields')
    ref.require(data['schema'] == 'synthetic-hypothesis-counts-v1' and data['origin'] == 'synthetic_hand', 'synthetic only')
    targets, rows, paired, flow = data['targets'], data['counts'], data['paired'], data['flow']
    ref.require(set(targets) == set(rows) == set(paired) == set(flow) == set(CONDITIONS), 'five conditions required')
    ref.require(all(targets[c] in CARDS for c in CONDITIONS), 'unsupported target')
    for c in CONDITIONS:
        ref.require(set(rows[c]) == set(CARDS) | {'other_valid'}, 'roster mismatch')
        ref.require(all(type(v) is int and v >= 0 for v in rows[c].values()), 'bad counts')
        ref.require(set(paired[c]) == {'target','own','other'}, 'paired counts required')
        ref.require(all(type(v) is int and v >= 0 for v in paired[c].values()), 'bad paired counts')
        ref.require(sum(paired[c].values()) <= sum(rows[c].values()), 'subgroup exceeds valid wisdom count')
        ref.require(paired[c]['target'] <= rows[c][targets[c]], 'paired target exceeds overall target')
        ref.require(paired[c]['own'] + paired[c]['other'] <= sum(rows[c].values()) - rows[c][targets[c]], 'paired nontarget exceeds overall nontarget')
        ref.require(set(flow[c]) == {'wisdom_skip','wisdom_missing','self_other','self_blank_other','self_skip','self_missing'}, 'flow fields')
        ref.require(all(type(v) is int and v >= 0 for v in flow[c].values()), 'bad flow counts')
        ref.require(sum(paired[c].values()) + sum(flow[c][k] for k in ('self_other','self_blank_other','self_skip','self_missing')) <= sum(rows[c].values()), 'self-report flow exceeds valid wisdom')
    totals = {c: sum(rows[c].values()) for c in CONDITIONS}
    h1 = {c: ref.binomial_tail(rows[c][targets[c]], totals[c], F(1,7)) if totals[c] else None for c in CONDITIONS}
    components = {}
    for c in CONDITIONS:
        if not totals[c] or any(not totals[d] for d in CONDITIONS if d != c):
            components[c] = None
            continue
        components[c] = ref.intersection([ref.h2_pair(rows[c][targets[c]],totals[c],rows[d][targets[c]],totals[d]) for d in CONDITIONS if d != c])
    h3 = {}
    for c in CONDITIONS:
        row = paired[c]; n = sum(row.values()); discord = row['target'] + row['own']
        if not n or not discord:
            h3[c] = None
        else:
            chance = ref.binomial_tail(row['target'], n, F(1,7))
            own = ref.binomial_tail(row['target'], discord, F(1,2))
            h3[c] = ref.encoded(max(chance, own))
    duplicate_targets = sorted({s for s in targets.values() if list(targets.values()).count(s)>1})
    technical = any(components[c] and components[c]['status']=='technical_unresolved' for c in CONDITIONS)
    if technical:
        return {'adopted':False,'status':'technical_unresolved','reason':'h2_component_failed',
                'target_map':targets,'H2':components,'H2_five_holm':None,'three_global_holm':None}
    # Endpoint-wise Holm bounds handle uncertain CP inversions conservatively.
    h2_bounds = [ref.interval(components[c]['p']) if components[c] and components[c]['status']=='available' else (F(1),F(1)) for c in CONDITIONS]
    lower = ref.holm_exact([x[0] for x in h2_bounds]); upper = ref.holm_exact([x[1] for x in h2_bounds])
    h1global = ref.bracket(max(h1.values()),max(h1.values())) if all(v is not None for v in h1.values()) else None
    h2global = ref.intersection([components[c] if components[c] else ref.unavailable('empty_condition') for c in CONDITIONS])
    if duplicate_targets and not technical:
        h2global = ref.unavailable('contradictory_strict_duplicate_targets')
    h3global = ref.bracket(max(ref.decoded(h3[c]) for c in CONDITIONS),max(ref.decoded(h3[c]) for c in CONDITIONS)) if all(h3[c] is not None for c in CONDITIONS) else None
    global_inputs=[h1global,h2global['p'] if h2global['status']=='available' else None,h3global]
    global_bounds=[ref.interval(x) if x else (F(1),F(1)) for x in global_inputs]
    gl=ref.holm_exact([x[0] for x in global_bounds]); gu=ref.holm_exact([x[1] for x in global_bounds])
    return {'adopted':False, 'target_map':targets, 'duplicate_targets':duplicate_targets,
            'all_five_strict_h2_possible':not bool(duplicate_targets),
            'H1':{c:ref.encoded(h1[c]) if h1[c] is not None else None for c in CONDITIONS},
            'H2':components, 'H2_five_holm':{c:ref.bracket(lower[i],upper[i]) if not technical and components[c] and components[c]['status']=='available' else None for i,c in enumerate(CONDITIONS)},
            'H3':h3, 'flow':flow, 'H2_global':h2global,
            'three_global_holm':{name:ref.bracket(gl[i],gu[i]) if not technical and global_inputs[i] else None for i,name in enumerate(('H1','H2','H3'))},
            'note':'Named-self-report mismatch only; Other self-report excluded and reported. Global H2 unavailable for duplicate targets.'}
