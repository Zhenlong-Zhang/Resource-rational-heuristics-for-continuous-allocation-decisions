"""R15 G crossing actor and its assumed personal-operation tariff.

This is the deterministic native-lower member, not the older equal mixture
of reflected ties. Inputs are ordered one-decimal displayed needs, positive
integer millihours, and a positive finite binary64 loss multiplier. Scores use
the accepted scalar binary64 recipe, not a directed mathematical certificate.
An ambiguous comparison has no selected action or terminal-response charge.
The tariff describes assumed actor time, not measured time or CPU time.
"""

from collections import Counter
from decimal import Decimal
from fractions import Fraction
import math
import re

ACTOR_IDENTITY = "G-crossing-scalar-f64-fixed-lower-v1"
KNOWN_SECONDS = {
    "read_scalar": "1/2", "retrieve_rule": "1/4", "int_add": "1/2",
    "int_sub": "1/2", "float_sub": "1/2", "int_mul": "1",
    "float_mul": "1", "float_div": "1", "compare_ge": "1/4",
    "compare_eq": "1/4", "compare_le": "1/4", "compare_ne": "1/4",
    "compare_lt": "1/4", "common_execution": "53/20",
}
UNKNOWN_OPERATIONS = frozenset((
    "decimal_to_tenths", "floor_div", "clip_int", "int_mod", "to_f64",
    "float_abs", "int_abs", "sqrt_f64", "float_neg", "logic_and",
    "logic_not", "logic_or", "store", "local_access",
    "native_select_lower", "native_select_if",
))


def _tenths(text):
    if not isinstance(text, str) or not re.fullmatch(r"(?:[1-9][0-9]?|100)\.[0-9]", text):
        raise ValueError("display must be an exact one-decimal string")
    value = Decimal(text) * 10
    if not 10 <= value <= 1000:
        raise ValueError("display outside task support")
    return int(value)


def _encoded(value):
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("nonfinite binary64 operand")
        return {"binary64Hex": value.hex()}
    return value


class _Trace:
    def __init__(self, state):
        self.state, self.values, self.events = state, {}, []

    def event(self, operation, inputs, output):
        self.events.append({"id": f"{self.state}:{len(self.events)}", "operation": operation,
                            "coefficientId": operation, "inputs": inputs, "output": _encoded(output)})

    def initial(self, name, value):
        self.event("read_scalar", [name], value)
        self.event("store", [name], value)
        self.values[name] = value

    def op(self, name, operation, arguments, function):
        actual, labels = [], []
        for arg in arguments:
            if isinstance(arg, str):
                value = self.values[arg]
                self.event("local_access", [arg], value)
                labels.append(arg)
            else:
                value = arg
                labels.append({"literal": _encoded(value)})
            actual.append(value)
        result = function(*actual)
        self.event(operation, labels, result)
        self.event("store", [name], result)
        self.values[name] = result
        return result

    def copy(self, name, source):
        value = self.values[source]
        self.event("local_access", [source], value)
        self.event("store", [name], value)
        self.values[name] = value
        return value


def decide_g(a_text, b_text, budget, loss, state="fixture"):
    """Return the accepted scalar actor's chosen index and operation trace.

    ``budget`` is in integer millihours; the index is on the 0..1000 grid.
    A result with status ``ambiguous`` is incomplete and must not be scored
    as a selected action. This function does not certify a mathematical optimum.
    """
    _tenths(a_text)
    _tenths(b_text)
    if (type(budget) is not int or budget <= 0 or
            not isinstance(loss, (int, float)) or isinstance(loss, bool)):
        raise ValueError("positive integer budget and positive finite loss required")
    loss = float(loss)
    if not math.isfinite(loss) or loss <= 0:
        raise ValueError("positive finite loss required")
    if not isinstance(state, str) or not state:
        raise ValueError("nonempty event-state identifier required")
    t = _Trace(state)
    t.event("retrieve_rule", [], ACTOR_IDENTITY)
    for name, value in (("a_text", a_text), ("b_text", b_text), ("B", budget), ("L", loss)):
        t.initial(name, value)
    op = t.op
    for name, kind, args, fn in (
        ("a", "decimal_to_tenths", ["a_text"], _tenths),
        ("b", "decimal_to_tenths", ["b_text"], _tenths),
        ("d", "int_sub", ["a", "b"], lambda x, y: x-y),
        ("e", "int_mul", [100, "d"], lambda x, y: x*y),
        ("n", "int_add", ["B", "e"], lambda x, y: x+y),
        ("z", "int_mul", [2, "B"], lambda x, y: x*y),
        ("q", "int_mul", [1000, "n"], lambda x, y: x*y),
        ("k", "floor_div", ["q", "z"], lambda x, y: x//y),
        ("lo", "clip_int", ["k", 0, 1000], lambda x, lo, hi: min(max(x, lo), hi)),
        ("h", "int_add", ["lo", 1], lambda x, y: x+y),
        ("hi", "clip_int", ["h", 0, 1000], lambda x, lo, hi: min(max(x, lo), hi)),
        ("rem", "int_mod", ["q", "z"], lambda x, y: x%y),
    ):
        op(name, kind, args, fn)
    for side, j in (("l", "lo"), ("h", "hi")):
        def calc(name, kind, args, fn):
            return op(side+name, kind, args, fn)
        calc("x1", "int_mul", ["B", j], lambda x, y: x*y)
        calc("x2", "int_mul", [100000, "a"], lambda x, y: x*y)
        calc("x3", "int_sub", [side+"x1", side+"x2"], lambda x, y: x-y)
        calc("x4", "to_f64", [side+"x3"], float)
        calc("sa", "float_div", [side+"x4", 1000000.0], lambda x, y: x/y)
        calc("y1", "int_sub", [1000, j], lambda x, y: x-y)
        calc("y2", "int_mul", ["B", side+"y1"], lambda x, y: x*y)
        calc("y3", "int_mul", [100000, "b"], lambda x, y: x*y)
        calc("y4", "int_sub", [side+"y2", side+"y3"], lambda x, y: x-y)
        calc("y5", "to_f64", [side+"y4"], float)
        calc("sb", "float_div", [side+"y5", 1000000.0], lambda x, y: x/y)
        for label, surplus in (("A", side+"sa"), ("B", side+"sb")):
            calc(label+"t", "float_abs", [surplus], abs)
            calc(label+"u", "sqrt_f64", [side+label+"t"], math.sqrt)
            positive = calc(label+"v", "compare_ge", [surplus, 0.0], lambda x, y: x >= y)
            if positive:
                t.copy(side+label+"score", side+label+"u")
            else:
                calc(label+"w", "float_mul", ["L", side+label+"u"], lambda x, y: x*y)
                calc(label+"score", "float_neg", [side+label+"w"], lambda x: -x)
        calc("gapdiff", "float_sub", [side+"Ascore", side+"Bscore"], lambda x, y: x-y)
        calc("gap", "float_abs", [side+"gapdiff"], abs)
    for name, kind, args, fn in (
        ("zero", "compare_eq", ["rem", 0], lambda x, y: x == y),
        ("same", "compare_eq", ["a", "b"], lambda x, y: x == y),
        ("sumidx", "int_add", ["lo", "hi"], lambda x, y: x+y),
        ("symmetric", "compare_eq", ["sumidx", 1000], lambda x, y: x == y),
        ("reflected", "logic_and", ["same", "symmetric"], lambda x, y: x and y),
        ("gapdiff", "float_sub", ["lgap", "hgap"], lambda x, y: x-y),
        ("gapabs", "float_abs", ["gapdiff"], abs),
        ("near", "compare_le", ["gapabs", 1e-12], lambda x, y: x <= y),
        ("distinct", "compare_ne", ["lo", "hi"], lambda x, y: x != y),
        ("notref", "logic_not", ["reflected"], lambda x: not x),
        ("notzero", "logic_not", ["zero"], lambda x: not x),
        ("p", "logic_and", ["near", "distinct"], lambda x, y: x and y),
        ("p2", "logic_and", ["p", "notref"], lambda x, y: x and y),
        ("ambiguous", "logic_and", ["p2", "notzero"], lambda x, y: x and y),
    ):
        op(name, kind, args, fn)
    chosen = None
    if not t.values["ambiguous"]:
        for name, kind, args, fn in (
            ("less", "compare_lt", ["lgap", "hgap"], lambda x, y: x < y),
            ("eq", "compare_eq", ["lgap", "hgap"], lambda x, y: x == y),
            ("dl0", "int_sub", ["lo", 500], lambda x, y: x-y),
            ("dl", "int_abs", ["dl0"], abs),
            ("dh0", "int_sub", ["hi", 500], lambda x, y: x-y),
            ("dh", "int_abs", ["dh0"], abs),
            ("closer", "compare_lt", ["dl", "dh"], lambda x, y: x < y),
            ("a1", "logic_and", ["eq", "closer"], lambda x, y: x and y),
            ("left", "logic_or", ["less", "a1"], lambda x, y: x or y),
            ("distsame", "compare_eq", ["dl", "dh"], lambda x, y: x == y),
            ("mirror", "logic_and", ["reflected", "distsame"], lambda x, y: x and y),
            ("mirrorTwo", "logic_and", ["mirror", "distinct"], lambda x, y: x and y),
        ):
            op(name, kind, args, fn)
        if t.values["mirrorTwo"]:
            chosen = op("choice", "native_select_lower", ["lo", "hi"], min)
        else:
            chosen = op("choice", "native_select_if", ["left", "lo", "hi"],
                        lambda flag, x, y: x if flag else y)
        t.event("common_execution", ["choice"], chosen)
    return {"actorIdentity": ACTOR_IDENTITY,
            "actorStatus": "ambiguous" if chosen is None else "candidate",
            "mathematicalCertification": "unresolved; independent reader required",
            "lo": t.values["lo"], "hi": t.values["hi"], "zero": t.values["zero"],
            "reflected": t.values["reflected"], "chosen": chosen,
            "counts": dict(Counter(event["operation"] for event in t.events)),
            "events": t.events}


def price_g_trace(actor):
    """Price a G trace; unknown durations remain symbolic and nonnegative.

    This checks trace structure and response ownership, not that a supplied
    trace authentically represents an execution of the actor.
    """
    if actor.get("actorIdentity") != ACTOR_IDENTITY:
        raise ValueError("unexpected actor identity")
    events = actor.get("events")
    if not isinstance(events, list) or not events:
        raise ValueError("nonempty event roster required")
    first_id = events[0].get("id", "")
    if not isinstance(first_id, str) or not first_id.endswith(":0"):
        raise ValueError("invalid event identity")
    state = first_id[:-2]
    if not state:
        raise ValueError("invalid event state")
    counts = Counter()
    for i, event in enumerate(events):
        operation = event.get("operation")
        if (event.get("id") != f"{state}:{i}" or event.get("coefficientId") != operation
                or operation not in KNOWN_SECONDS and operation not in UNKNOWN_OPERATIONS):
            raise ValueError("event order or coefficient ownership")
        counts[operation] += 1
    if dict(counts) != actor.get("counts"):
        raise ValueError("event count mismatch")
    complete = actor.get("actorStatus") == "candidate" and type(actor.get("chosen")) is int
    partial = actor.get("actorStatus") == "ambiguous" and actor.get("chosen") is None
    if not (complete or partial) or counts["common_execution"] != int(complete):
        raise ValueError("actor status or terminal response ownership")
    known = sum((Fraction(KNOWN_SECONDS[k])*v for k, v in counts.items() if k in KNOWN_SECONDS), Fraction())
    symbols = {k: v for k, v in sorted(counts.items()) if k in UNKNOWN_OPERATIONS}
    return {"schema": "g-symbolic-cost-v1",
            "actorIdentity": ACTOR_IDENTITY,
            "pathStatus": "complete-actor-path" if complete else "partial-incurred-only",
            "knownCoefficientsSeconds": dict(KNOWN_SECONDS),
            "unknownOpcodes": sorted(UNKNOWN_OPERATIONS),
            "eventCounts": dict(sorted(counts.items())), "knownSeconds": str(known),
            "symbolicUnknownSeconds": symbols,
            "oneSecondMemberSeconds": str(known + sum(symbols.values())),
            "assumptions": "declared operation-duration member; not measured human time"}


def evaluate_g(root):
    """Calculate G and its independent grid certificate for an admitted root.

    The caller must authenticate the root and regenerate its displayed inputs.
    """
    from . import g_certificate
    task = root['task']
    if (task['alpha'] != .5 or task['allocation_denominator'] != 1000 or
            task['gpa_scale'] <= 0):
        raise ValueError('Unsupported displayed-score task')
    display = root['display']['root']
    actor = decide_g(*display, task['total_millihours'], task['loss_multiplier'])
    certificate = g_certificate.certify(display, task['total_millihours'],
                                        task['loss_multiplier'], actor)
    return {'id': root['id'], 'actor': actor, 'ledger': price_g_trace(actor),
            'certificate': certificate,
            'scope': 'conditional on authenticated displayed inputs; unresolved is not a certified optimum'}
