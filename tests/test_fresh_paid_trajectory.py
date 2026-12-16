"""Synthetic-only traversal tests; no production random stream is sampled."""
import copy
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src.design_validation import fresh_paid_trajectory as fresh


class MockKernels:
    np = None
    canonical = staticmethod(lambda value: value)
    key_value = canonical
    payload = staticmethod(lambda value: json.dumps(value, sort_keys=True).encode())

    def __init__(self, corrupt=False):
        self.corrupt = corrupt

    def stable_identity(self, cfg, seed, population, condition, variant, replicate, main):
        return dict(seed=seed, population=population, condition=condition,
                    variant=variant, replicate=replicate, main=main)

    def make_key(self, ctx, logical, kind, index):
        return dict(group=ctx['bindings']['randomizationGroup'], logical=logical, kind=kind, index=index)

    def stream_draw(self, key, law):
        category = (2 if key['logical'] == 'A' else 8) if key['kind'] == 'latent' else 4
        return dict(key=key, category=category)

    def decision(self, cfg, task, state):
        if state['queryIndex'] == 0:
            return {'action': 'ask_A'}
        return {'action': 'ES', 'stop': {'action': 'ES', 'index': 500 if not self.corrupt else 501}}

    def paid_value(self, cfg, task, state, decision, draw):
        after = copy.deepcopy(state)
        after['budget'] -= task.config.cost_millihours
        after['queryIndex'] += 1
        after['counts'][0] += 1
        after['searchSecondsHex'] = (1.).hex()
        return {'before': copy.deepcopy(state), 'after': after, 'report': draw['category']}


class FreshTrajectoryTest(TestCase):
    def setUp(self):
        self.cfg = {'task': {'condition_id': 'C3', 'allocation_denominator': 1000,
                             'total_millihours': 100},
                    'valuation': {'rhoGPAperSecond': 0.0},
                    'state': {'budget': 100, 'logs': [[0.0], [0.0]]}, 'pathReports': []}
        self.root = {'conditionId': 'C3', 'scheduleVariant': 0, 'mainIndex': 1,
                     'definition': {'budgetMillihours': 100}, 'logicalToDisplayed': ['B', 'A'],
                     'initialLogs': [[0.0], [0.0]]}
        self.coords = dict(seed=1, populationId='mock', condition='C3', variant=0, replicate=1, main=1)
        self.task = SimpleNamespace(config=SimpleNamespace(max_assessments=10, cost_millihours=10),
                                    log_likelihood=[[0]] * 100)
        self.laws = {'A': [0], 'B': [0]}

    @staticmethod
    def terminal(cfg, ctx, state, stop, price, canonical):
        return {'action': stop['action'], 'index': stop['index'], 'randomEvent': None}

    def pair(self, kernel, run='test-run'):
        ctx = fresh._context(kernel, self.cfg, self.coords, run)
        return {side: kernel.stream_draw(kernel.make_key(ctx, side, 'latent', 0), self.laws[side])
                for side in ('A', 'B')}

    def test_independent_mock_paths_and_logical_mapping(self):
        pair = self.pair(MockKernels())
        p = fresh._producer_path(MockKernels(), self.task, self.cfg, self.root, self.coords,
                                 'test-run', 'rho_0', pair, self.terminal)
        r = fresh._reader_path(MockKernels(), self.task, self.cfg, self.root, self.coords,
                               'test-run', 'rho_0', pair, self.terminal)
        self.assertEqual(p, r)
        self.assertEqual(p[0]['budget'], 90)
        report = next(event for name, event in p[2] if name == 'report')
        self.assertEqual(report['key']['logical'], 'B')
        self.assertIn('test-run', report['key']['group'])

    def test_reader_disagreement_is_refused(self):
        with patch.object(fresh.policy, 'validate'), patch.object(fresh, 'TaskConfig'), \
             patch.object(fresh, 'BudgetTask', return_value=self.task), \
             patch.object(fresh, 'producer', MockKernels()), patch.object(fresh, 'reader', MockKernels(True)), \
             patch.object(fresh, '_terminal', side_effect=self.terminal), \
             patch.object(fresh, '_terminal_reference', side_effect=self.terminal):
            # The terminal adapters receive one additional injected numpy argument.
            with patch.object(fresh, '_terminal', side_effect=lambda *a: self.terminal(*a[:-1])), \
                 patch.object(fresh, '_terminal_reference', side_effect=lambda *a: self.terminal(*a[:-1])):
                with self.assertRaisesRegex(ValueError, 'replay mismatch'):
                    fresh._run_admitted(self.root, self.cfg, self.coords, 'test-run', 'rho_0',
                                        self.pair(MockKernels()), self.pair(MockKernels()))

    def test_invalid_group_and_law_rejected_before_draws(self):
        with self.assertRaises(ValueError):
            fresh.run_group({}, 'unused', dict(self.coords, condition='C2'), 'test-run', self.laws)
        with self.assertRaisesRegex(ValueError, '100-point'):
            fresh.run_group({}, 'unused', self.coords, 'test-run', self.laws)

    def test_public_root_admission_failure_is_not_bypassed(self):
        laws = {'A': [0.] * 100, 'B': [0.] * 100}
        with patch.object(fresh.sensitivity, 'load_context', return_value={'reference': {}}), \
             patch.object(fresh.inputs, 'validate_roots', side_effect=ValueError('root identity')):
            with self.assertRaisesRegex(ValueError, 'root identity'):
                fresh.run_group({'forged': True}, 'unused', self.coords, 'test-run', laws)

    def test_root_derived_task_cannot_be_replaced_by_rate_config(self):
        laws = {'A': [0.] * 100, 'B': [0.] * 100}
        different = copy.deepcopy(self.cfg)
        different['task']['condition_id'] = 'C5'
        context = {'reference': {}}
        with patch.object(fresh.sensitivity, 'load_context', return_value=context), \
             patch.object(fresh.inputs, 'validate_roots', return_value=[self.root]), \
             patch.object(fresh.inputs, 'make_config', return_value=self.cfg), \
             patch.object(fresh.sensitivity, 'rate_config', return_value=different):
            with self.assertRaisesRegex(ValueError, 'root-derived'):
                fresh.run_group({}, 'unused', self.coords, 'test-run', laws)

    def test_group_binds_actual_laws_and_shares_one_checked_pair(self):
        laws = {'A': [0.] * 100, 'B': [0.] * 100}
        changed = copy.deepcopy(laws)
        changed['A'][0] = -1.
        context = {'reference': {}, 'inputFileSHA256': {'mock': 'source'}}
        def rate_config(ctx, root, price):
            cfg = copy.deepcopy(self.cfg)
            cfg['valuation'] = {'rhoGPAperSecond': dict(fresh.sensitivity.RATES)[price],
                                'description': fresh.sensitivity.DESCRIPTION}
            return cfg
        def endpoint(root, cfg, coords, run_id, price, pair_p, pair_r):
            self.assertEqual(pair_p, pair_r)
            return {'price': price, 'pair': copy.deepcopy(pair_p)}
        with patch.object(fresh.sensitivity, 'load_context', return_value=context), \
             patch.object(fresh.sensitivity, 'rate_config', side_effect=rate_config), \
             patch.object(fresh.inputs, 'validate_roots', return_value=[self.root]), \
             patch.object(fresh.inputs, 'make_config', return_value=self.cfg), \
             patch.object(fresh.inputs, 'scientific_digest', return_value='mock-root'), \
             patch.object(fresh.policy, 'validate'), \
             patch.object(fresh, 'producer', MockKernels()), patch.object(fresh, 'reader', MockKernels()), \
             patch.object(fresh, '_run_admitted', side_effect=endpoint):
            a = fresh.run_group({}, 'unused', self.coords, 'test-run', laws)
            b = fresh.run_group({}, 'unused', self.coords, 'test-run', changed)
        self.assertEqual(len(a['endpoints']), 5)
        self.assertTrue(all(row['pair'] == a['endpoints'][0]['pair'] for row in a['endpoints']))
        self.assertNotEqual(a['binding']['latentLawsSHA256'], b['binding']['latentLawsSHA256'])

    def test_c5_point001_group_identity_and_independent_mock_paths(self):
        coords = dict(self.coords, condition='C5')
        root = dict(self.root, conditionId='C5')
        cfg = copy.deepcopy(self.cfg)
        cfg['task']['condition_id'] = 'C5'
        laws = {'A': [0.] * 100, 'B': [0.] * 100}
        context = {'reference': {}, 'inputFileSHA256': {'mock': 'source'}}
        def rate_config(ctx, selected, price):
            value = copy.deepcopy(cfg)
            value['valuation'] = {'rhoGPAperSecond': dict(fresh.sensitivity.RATES)[price],
                                  'description': fresh.sensitivity.DESCRIPTION}
            return value
        def endpoint(selected, config, identity, run_id, price, pair_p, pair_r):
            p = fresh._producer_path(MockKernels(), self.task, config, selected, identity,
                                     run_id, price, pair_p, self.terminal)
            r = fresh._reader_path(MockKernels(), self.task, config, selected, identity,
                                   run_id, price, pair_r, self.terminal)
            self.assertEqual(p, r)
            return {'price': price, 'pair': p[1]}
        with patch.object(fresh.sensitivity, 'load_context', return_value=context), \
             patch.object(fresh.sensitivity, 'rate_config', side_effect=rate_config), \
             patch.object(fresh.inputs, 'validate_roots', return_value=[root]), \
             patch.object(fresh.inputs, 'make_config', return_value=cfg), \
             patch.object(fresh.inputs, 'scientific_digest', return_value='mock-root'), \
             patch.object(fresh.policy, 'validate'), \
             patch.object(fresh, 'producer', MockKernels()), patch.object(fresh, 'reader', MockKernels()), \
             patch.object(fresh, '_run_admitted', side_effect=endpoint):
            result = fresh.run_group({}, 'unused', coords, 'test-run', laws)
        members = {row['price']: row for row in result['endpoints']}
        self.assertEqual(len(members), 5)
        self.assertEqual(members['rho_0.001']['policyIdentity'],
                         'current-source-not-historical-or-adopted-saved-policy')
        self.assertNotIn('rho_0.01', members)
        self.assertTrue(all(row['pair'] == members['rho_0.001']['pair'] for row in members.values()))

    def test_run_id_separates_domains_and_prices_share_latent_keys(self):
        k = MockKernels()
        a = fresh._context(k, self.cfg, self.coords, 'mock-a')
        b = fresh._context(k, self.cfg, self.coords, 'mock-b')
        latent_a = k.make_key(a, 'A', 'latent', 0)
        self.assertNotEqual(latent_a, k.make_key(b, 'A', 'latent', 0))
        pair = self.pair(k, 'mock-a')
        p0 = fresh._producer_path(k, self.task, self.cfg, self.root, self.coords,
                                  'mock-a', 'rho_0', pair, self.terminal)
        p1 = fresh._producer_path(k, self.task, self.cfg, self.root, self.coords,
                                  'mock-a', 'rho_0.00001', pair, self.terminal)
        self.assertEqual(p0[1], p1[1])
        self.assertEqual(p0[1]['A']['key'], latent_a)
        bad = copy.deepcopy(pair)
        bad['A']['key']['group'] = 'other-run'
        with self.assertRaisesRegex(ValueError, 'latent key'):
            fresh._producer_path(k, self.task, self.cfg, self.root, self.coords,
                                 'mock-a', 'rho_0', bad, self.terminal)

    def test_random_terminal_independent_reconstruction(self):
        class FakeRandom:
            class PCG64:
                def __init__(self, seed):
                    self.seed = seed

            class Generator:
                def __init__(self, engine):
                    self.engine = engine

                def random(self):
                    return 0.25

        fake_np = SimpleNamespace(random=FakeRandom)
        cfg = copy.deepcopy(self.cfg)
        cfg['random'] = {'probabilities': [0.0, 1.0]}
        state = fresh._initial(self.root)
        ctx = {'run': 'mock-a', 'identity': {'mock': True}}
        stop = {'action': 'random'}
        p = fresh._terminal(cfg, ctx, state, stop, 'rho_0', lambda x: x, fake_np)
        r = fresh._terminal_reference(cfg, ctx, state, stop, 'rho_0', lambda x: x, fake_np)
        self.assertEqual(p, r)
        self.assertEqual(p['index'], 1)
        other = fresh._terminal(cfg, ctx, state, stop, 'rho_0.0001', lambda x: x, fake_np)
        self.assertNotEqual(p['randomEvent']['keySHA256'], other['randomEvent']['keySHA256'])
