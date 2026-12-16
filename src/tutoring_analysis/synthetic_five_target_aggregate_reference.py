"""Independent fixed-roster reader for the five-target synthetic design."""
import json
from pathlib import Path


def receive(paths):
    scenarios = ('global_null', 'moderate', 'strong')
    conditions = ('C1', 'C2', 'C3', 'C4', 'C5')
    expected = [(0, 128), (128, 1000)] + [(i, i + 1000) for i in range(1000, 9000, 1000)]
    if len(paths) != 30:
        raise ValueError('exactly 30 shard paths required')
    seen = {}
    for path in paths:
        value = json.loads(Path(path).read_text())
        idx, lo, hi = value['scenario_index'], value['start'], value['stop_exclusive']
        if type(idx) is not int or idx not in range(3) or (lo, hi) not in expected:
            raise ValueError('unexpected exact range')
        key = (idx, lo, hi)
        if key in seen:
            raise ValueError('duplicate scientific range')
        if (value['schema'] != 'synthetic-five-target-power-v1' or value['scenario'] != scenarios[idx]
                or value['seed_formula'] != '741602001+10000000*scenario_index+replicate_index'
                or value['assigned_per_condition'] != 100 or value['valid_probability'] != 0.85
                or value['replications'] != hi - lo or set(value['each_reject']) != set(conditions)):
            raise ValueError('scientific design or denominator changed')
        n = hi - lo
        fields = ('any_reject', 'all_reject', 'unavailable', 'boundary_unresolved')
        numbers = [value[k] for k in fields] + [value['each_reject'][c] for c in conditions]
        if any(type(x) is not int or not 0 <= x <= n for x in numbers):
            raise ValueError('invalid per-shard counts')
        if value['any_reject'] + value['unavailable'] > n or any(
                not value['all_reject'] <= value['each_reject'][c] <= value['any_reject']
                for c in conditions):
            raise ValueError('impossible joint counts')
        seen[key] = value
    if set(seen) != {(i, lo, hi) for i in range(3) for lo, hi in expected}:
        raise ValueError('missing or extra scientific range')
    output = {}
    for i, name in enumerate(scenarios):
        parts = [seen[(i, lo, hi)] for lo, hi in expected]
        out = {'replications': 9000,
               'each_reject': {c: sum(r['each_reject'][c] for r in parts) for c in conditions}}
        for key in ('any_reject', 'all_reject', 'unavailable', 'boundary_unresolved'):
            out[key] = sum(r[key] for r in parts)
        output[name] = out
    return output
