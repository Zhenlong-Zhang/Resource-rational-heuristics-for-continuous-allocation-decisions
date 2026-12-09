"""Regenerate and fingerprint the fixed-input numerical member from public source."""
import hashlib
import json
from pathlib import Path

import numpy as np

from . import personal_time_inputs as inputs
from . import personal_time_sensitivity as sensitivity
from . import paper_reproduction

FINGERPRINT_SHA256 = '689825345b9e36ef7090b324ab786e6aa53cb28d8f6b86b126316968a8fcb356'


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def historical_member(raw):
    """Recompute the original ordered binary64 CDF; identity is checked separately."""
    x = np.asarray([float.fromhex(value) for value in raw], dtype=float)
    if x.shape != (100,) or not np.isfinite(x).all():
        raise ValueError('Expected 100 finite log weights')
    maximum = np.max(x, keepdims=True)
    logs = x - (maximum + np.log(np.sum(np.exp(x-maximum), keepdims=True))).reshape(())
    probabilities = np.exp(logs)
    total = 0.0
    cdf = []
    for value in probabilities:
        total = float(np.add(np.float64(total), np.float64(value)))
        cdf.append(total.hex())
    return cdf


def load(policy_directory, fingerprints_path, repository):
    """Use independently checked public policy inputs and exact numerical fingerprints.

    This verifies finite scientific inputs, not historical event recovery or
    universal cross-platform binary64 equivalence.
    """
    raw_fingerprints = Path(fingerprints_path).read_bytes()
    if hashlib.sha256(raw_fingerprints).hexdigest() != FINGERPRINT_SHA256:
        raise ValueError('Accepted source fingerprints differ')
    expected = json.loads(raw_fingerprints)
    if (expected['schema'] != 'c24-high-price-source-fingerprints-v1' or
            expected['price'] != ['1', '100'] or expected['grid'] != str(1 << 53)):
        raise ValueError('Unexpected fixed numerical target')
    recipe = Path(repository) / 'configs/personal_time_sensitivity.json'
    context = sensitivity.load_context(recipe)
    selected = inputs.selection([dict(zip(inputs.FIELDS, key)) for key in sorted(inputs.ORIGINAL)])
    roots, run, output = sensitivity.load_roots(context, selected, policy_directory)
    root_map = {inputs.coordinates(root): root for root in roots}
    result = []
    for target in expected['conditions']:
        condition = target['condition']
        if condition not in ('C2', 'C4'):
            raise ValueError('Unexpected condition')
        laws, law_index, entries, decoded = [], {}, [], []
        for variant in range(9):
            for main in range(1, 11):
                root = root_map[condition, variant, main]
                cfg = sensitivity.rate_config(context, root, 'rho_0.01')
                record = paper_reproduction.check_trial(context, root, cfg, run, 'rho_0.01', output)
                payload = record['payload']
                decision, state = payload['initialDecision'], payload['finalState']
                if (payload['endpointKind'] != 'expected_only' or state['queryIndex'] != 0 or
                        state['budget'] != root['definition']['budgetMillihours'] or
                        decision['action'] in ('ask_A', 'ask_B', 'random') or
                        decision['stop']['index'] != payload['terminal']['intendedIndex']):
                    raise ValueError('Expected fixed no-question initial decision')
                ids, cdfs = [], []
                for logical in ('A', 'B'):
                    slot = root['logicalToDisplayed'].index(logical)
                    raw = tuple(float(x).hex() for x in root['initialLogs'][slot])
                    if raw not in law_index:
                        law_index[raw] = len(laws)
                        cdf = historical_member(raw)
                        laws.append({'rawLogSHA256': digest(raw), 'cdfSHA256': digest(cdf)})
                    else:
                        cdf = historical_member(raw)
                    ids.append(law_index[raw])
                    cdfs.append(cdf)
                entry = {'variant': variant, 'main': main,
                         'budgetMillihours': root['definition']['budgetMillihours'],
                         'firstLogical': root['logicalToDisplayed'][0],
                         'firstDisplayIndex': decision['stop']['index'], 'lawA': ids[0], 'lawB': ids[1]}
                entries.append(entry)
                decoded.append({**entry, 'cdfA': cdfs[0], 'cdfB': cdfs[1]})
        if laws != target['lawFingerprints'] or digest(entries) != target['actionTableSHA256']:
            raise ValueError('Regenerated fixed actions or finite binary64 law differ from accepted target')
        result.append({'condition': condition, 'roots': decoded})
    if [x['condition'] for x in result] != ['C2', 'C4']:
        raise ValueError('Incomplete condition roster')
    return result
