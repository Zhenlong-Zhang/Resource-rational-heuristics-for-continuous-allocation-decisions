"""Independent G scalar trace replay and assumed-tariff readback.

Inputs are supplied and bound by the caller; no private provenance is checked.
"""
from collections import Counter
from fractions import Fraction
import math
import re

KNOWN = {'read_scalar':'1/2', 'retrieve_rule':'1/4', 'int_add':'1/2',
         'int_sub':'1/2', 'float_sub':'1/2', 'int_mul':'1', 'float_mul':'1',
         'float_div':'1', 'compare_ge':'1/4', 'compare_eq':'1/4',
         'compare_le':'1/4', 'compare_ne':'1/4', 'compare_lt':'1/4',
         'common_execution':'53/20'}
UNKNOWN = frozenset(('decimal_to_tenths','floor_div','clip_int','int_mod','to_f64',
                     'float_abs','int_abs','sqrt_f64','float_neg','logic_and',
                     'logic_not','logic_or','store','local_access',
                     'native_select_lower','native_select_if'))


IDENTITY = 'G-crossing-scalar-f64-fixed-lower-v1'


def encoded(x):
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError('nonfinite')
        return {'binary64Hex': x.hex()}
    return x


class Reader:
    def __init__(self, events, state):
        self.events, self.pos, self.v, self.state = events, 0, {}, state

    def event(self, op, inputs, output):
        if self.pos >= len(self.events):
            raise ValueError('missing event')
        want = {'id': f'{self.state}:{self.pos}', 'operation': op,
                'coefficientId': op, 'inputs': inputs, 'output': encoded(output)}
        if self.events[self.pos] != want:
            raise ValueError('event mismatch at ' + str(self.pos))
        self.pos += 1

    def initial(self, name, value):
        self.event('read_scalar', [name], value)
        self.event('store', [name], value)
        self.v[name] = value

    def op(self, target, opcode, operands, fn):
        values, labels = [], []
        for operand in operands:
            if isinstance(operand, str):
                val = self.v[operand]
                self.event('local_access', [operand], val)
                labels.append(operand)
            else:
                val = operand
                labels.append({'literal': encoded(val)})
            values.append(val)
        value = fn(*values)
        self.event(opcode, labels, value)
        self.event('store', [target], value)
        self.v[target] = value
        return value

    def copy(self, target, source):
        value = self.v[source]
        self.event('local_access', [source], value)
        self.event('store', [target], value)
        self.v[target] = value


def verify(display, budget, loss, actor, ledger):
    """Replay supplied events and check assumed costs, not input provenance or optimality."""
    if (not isinstance(display, (list, tuple)) or len(display) != 2
            or any(not isinstance(x, str) or not re.fullmatch(r"(?:[1-9][0-9]?|100)\.[0-9]", x)
                   or not 10 <= Fraction(x) * 10 <= 1000 for x in display)
            or type(budget) is not int or budget <= 0
            or isinstance(loss, bool) or not isinstance(loss, (int, float))
            or not math.isfinite(float(loss)) or float(loss) <= 0):
        raise ValueError('invalid inputs')
    if actor['actorIdentity'] != IDENTITY:
        raise ValueError('actor identity')
    events = actor['events']
    if not isinstance(events, list) or not events:
        raise ValueError('empty events')
    first = events[0].get('id')
    if not isinstance(first, str) or not first.endswith(':0') or not first[:-2]:
        raise ValueError('event state')
    reader = Reader(events, first[:-2])
    reader.event('retrieve_rule', [], IDENTITY)
    for name, value in zip(('a_text', 'b_text', 'B', 'L'),
                           (*display, budget, float(loss))):
        reader.initial(name, value)
    def tenths(s):
        v = Fraction(s) * 10
        if v.denominator != 1 or not 10 <= v <= 1000:
            raise ValueError('display')
        return int(v)
    o = reader.op
    o('a','decimal_to_tenths',['a_text'],tenths); o('b','decimal_to_tenths',['b_text'],tenths)
    instructions = [
        ('d','int_sub',['a','b'],lambda x,y:x-y), ('e','int_mul',[100,'d'],lambda x,y:x*y),
        ('n','int_add',['B','e'],lambda x,y:x+y), ('z','int_mul',[2,'B'],lambda x,y:x*y),
        ('q','int_mul',[1000,'n'],lambda x,y:x*y), ('k','floor_div',['q','z'],lambda x,y:x//y),
        ('lo','clip_int',['k',0,1000],lambda x,l,h:min(max(x,l),h)),
        ('h','int_add',['lo',1],lambda x,y:x+y),
        ('hi','clip_int',['h',0,1000],lambda x,l,h:min(max(x,l),h)),
        ('rem','int_mod',['q','z'],lambda x,y:x%y),
    ]
    for target, opcode, operands, fn in instructions:
        o(target, opcode, operands, fn)
    for side, j in (('l','lo'),('h','hi')):
        table = [
            ('x1','int_mul',['B',j],lambda x,y:x*y), ('x2','int_mul',[100000,'a'],lambda x,y:x*y),
            ('x3','int_sub',[side+'x1',side+'x2'],lambda x,y:x-y), ('x4','to_f64',[side+'x3'],float),
            ('sa','float_div',[side+'x4',1000000.0],lambda x,y:x/y),
            ('y1','int_sub',[1000,j],lambda x,y:x-y), ('y2','int_mul',['B',side+'y1'],lambda x,y:x*y),
            ('y3','int_mul',[100000,'b'],lambda x,y:x*y), ('y4','int_sub',[side+'y2',side+'y3'],lambda x,y:x-y),
            ('y5','to_f64',[side+'y4'],float), ('sb','float_div',[side+'y5',1000000.0],lambda x,y:x/y),
        ]
        for target, opcode, operands, fn in table:
            o(side+target,opcode,operands,fn)
        for label, surplus in (('A',side+'sa'),('B',side+'sb')):
            prefix = side+label
            o(prefix+'t','float_abs',[surplus],abs)
            o(prefix+'u','sqrt_f64',[prefix+'t'],math.sqrt)
            if o(prefix+'v','compare_ge',[surplus,0.0],lambda x,y:x>=y):
                reader.copy(prefix+'score',prefix+'u')
            else:
                o(prefix+'w','float_mul',['L',prefix+'u'],lambda x,y:x*y)
                o(prefix+'score','float_neg',[prefix+'w'],lambda x:-x)
        o(side+'gapdiff','float_sub',[side+'Ascore',side+'Bscore'],lambda x,y:x-y)
        o(side+'gap','float_abs',[side+'gapdiff'],abs)
    guard = [
        ('zero','compare_eq',['rem',0],lambda x,y:x==y), ('same','compare_eq',['a','b'],lambda x,y:x==y),
        ('sumidx','int_add',['lo','hi'],lambda x,y:x+y), ('symmetric','compare_eq',['sumidx',1000],lambda x,y:x==y),
        ('reflected','logic_and',['same','symmetric'],lambda x,y:x and y),
        ('gapdiff','float_sub',['lgap','hgap'],lambda x,y:x-y), ('gapabs','float_abs',['gapdiff'],abs),
        ('near','compare_le',['gapabs',1e-12],lambda x,y:x<=y), ('distinct','compare_ne',['lo','hi'],lambda x,y:x!=y),
        ('notref','logic_not',['reflected'],lambda x:not x), ('notzero','logic_not',['zero'],lambda x:not x),
        ('p','logic_and',['near','distinct'],lambda x,y:x and y), ('p2','logic_and',['p','notref'],lambda x,y:x and y),
        ('ambiguous','logic_and',['p2','notzero'],lambda x,y:x and y),
    ]
    for target, opcode, operands, fn in guard:
        o(target,opcode,operands,fn)
    chosen = None
    if not reader.v['ambiguous']:
        decision = [
            ('less','compare_lt',['lgap','hgap'],lambda x,y:x<y), ('eq','compare_eq',['lgap','hgap'],lambda x,y:x==y),
            ('dl0','int_sub',['lo',500],lambda x,y:x-y), ('dl','int_abs',['dl0'],abs),
            ('dh0','int_sub',['hi',500],lambda x,y:x-y), ('dh','int_abs',['dh0'],abs),
            ('closer','compare_lt',['dl','dh'],lambda x,y:x<y), ('a1','logic_and',['eq','closer'],lambda x,y:x and y),
            ('left','logic_or',['less','a1'],lambda x,y:x or y), ('distsame','compare_eq',['dl','dh'],lambda x,y:x==y),
            ('mirror','logic_and',['reflected','distsame'],lambda x,y:x and y),
            ('mirrorTwo','logic_and',['mirror','distinct'],lambda x,y:x and y),
        ]
        for target, opcode, operands, fn in decision:
            o(target,opcode,operands,fn)
        if reader.v['mirrorTwo']:
            chosen=o('choice','native_select_lower',['lo','hi'],min)
        else:
            chosen=o('choice','native_select_if',['left','lo','hi'],lambda flag,x,y:x if flag else y)
        reader.event('common_execution',['choice'],chosen)
    if (reader.pos != len(reader.events) or actor['chosen'] != chosen
            or actor['lo'] != reader.v['lo'] or actor['hi'] != reader.v['hi']
            or actor['zero'] != reader.v['zero'] or actor['reflected'] != reader.v['reflected']
            or actor['actorStatus'] != ('ambiguous' if chosen is None else 'candidate')
            or actor['counts'] != dict(Counter(event['operation'] for event in reader.events))):
        raise ValueError('trace closure')
    counts = Counter(event['operation'] for event in events)
    if any(op not in KNOWN and op not in UNKNOWN for op in counts):
        raise ValueError('unknown opcode')
    complete = actor['actorStatus'] == 'candidate' and type(chosen) is int
    if counts['common_execution'] != int(complete):
        raise ValueError('response count')
    known = sum((Fraction(KNOWN[op]) * n for op, n in counts.items()
                 if op in KNOWN), Fraction())
    symbolic = {op: n for op, n in sorted(counts.items()) if op in UNKNOWN}
    expected = {
        'schema': 'g-symbolic-cost-v1', 'actorIdentity': IDENTITY,
        'pathStatus': 'complete-actor-path' if complete else 'partial-incurred-only',
        'knownCoefficientsSeconds': KNOWN, 'unknownOpcodes': sorted(UNKNOWN),
        'eventCounts': dict(sorted(counts.items())), 'knownSeconds': str(known),
        'symbolicUnknownSeconds': symbolic,
        'oneSecondMemberSeconds': str(known + sum(symbolic.values())),
        'assumptions': 'declared operation-duration member; not measured human time',
    }
    if ledger != expected:
        raise ValueError('cost output differs from independent typed arithmetic')
    return {'status': 'PASS_TRACE_AND_COST_ARITHMETIC_ONLY',
            'events': reader.pos, 'chosen': chosen,
            'pathStatus': expected['pathStatus'],
            'limitations': 'Caller binds inputs; no provenance, optimality, historical compatibility or human duration proven.'}
