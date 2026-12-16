"""Software-only fragment roster tests; no numerical model draws."""
import importlib.util
import copy
from fractions import Fraction
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('assemble_fresh', ROOT / 'scripts/assemble_fresh_folded_gap.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def sample():
    prices = module.fresh_folded_gap.PRICES
    def rows(condition, price, epoch, variant):
        result = []
        for rep in range(1, 11):
            for main in range(1, 11):
                share = Fraction(main, 10)
                result.append({'condition': condition, 'price': price, 'epoch': epoch, 'variant': variant,
                               'main': main, 'replicateId': rep, 'latentDisplayed': [10 + main, 10],
                               'logicalToDisplayed': ['A', 'B'], 'rootSHA256': 'root',
                               'rootScientificSHA256': 'root', 'groupBindingSHA256': 'binding',
                               'initialBudget': 1000, 'nonTie': True, 'status': 'complete', 'reason': None,
                               'higherNeedShare': [str(share.numerator), str(share.denominator)]})
        return result
    cells = []
    for condition in ('C1', 'C2', 'C3', 'C4', 'C5'):
        for price in prices:
            if condition in ('C3', 'C5') and price != 'rho_0.01':
                continue
            cells.append({'schema': 'fresh-folded-gap-fragment-v1', 'condition': condition, 'price': price,
                          'epoch': 'synthetic', 'historicalEquivalence': False,
                          'randomization': {'group': 'test-' + condition, 'seed': 17},
                          'runtime': {}, 'sourceSHA256': {}, 'scope': 'synthetic',
                          'schedules': [{'variant': v, 'rows': rows(condition, price, 'synthetic', v),
                                         'replicates': list(range(1, 11)), 'block': 0}
                                        for v in range(9)]})
    paid = []
    for condition in ('C3', 'C5'):
        for variant in range(9):
            paid.append({'schema': 'fresh-paid-fold-schedule-v1', 'condition': condition, 'variant': variant,
                         'historicalEquivalence': False,
                         'scope': 'synthetic',
                         'binding': {'condition': condition, 'runId': 'test', 'seed': 17,
                                     'preparedBindingSHA256': 'x', 'sourceSHA256': {}, 'runtime': {}},
                         'fragments': [{'condition': condition, 'variant': variant, 'price': price,
                                        'epoch': 'synthetic-paid', 'replicateIds': list(range(1, 11)),
                                        'rows': rows(condition, price, 'synthetic-paid', variant)}
                                       for price in prices if price != 'rho_0.01']})
    return cells, paid


class FreshAssemblyTest(unittest.TestCase):
    def test_complete_roster_and_unverified_scope(self):
        cells, paid = sample()
        result = module.assemble(cells, paid)
        self.assertEqual(len(result['cells']), 30)
        self.assertFalse(result['historicalEquivalence'])
        reduce_spec = importlib.util.spec_from_file_location('conditional_reduce', ROOT / 'scripts/reduce_figure4_trials.py')
        reducer = importlib.util.module_from_spec(reduce_spec)
        reduce_spec.loader.exec_module(reducer)
        self.assertEqual(len(reducer.calculate(result)['cells']), 30)

    def test_missing_duplicate_and_mixed_run_rejected(self):
        cells, paid = sample()
        with self.assertRaises(ValueError):
            module.assemble(cells[:-1], paid)
        with self.assertRaises(ValueError):
            module.assemble(cells + cells[:1], paid)
        changed_blocks = copy.deepcopy(cells)
        changed_blocks[0]['schedules'][0]['block'] = 1
        with self.assertRaises(ValueError):
            module.assemble(changed_blocks, paid)
        changed = copy.deepcopy(paid)
        changed[0]['fragments'][0]['rows'][0]['latentDisplayed'] = [55, 10]
        with self.assertRaises(ValueError):
            module.assemble(cells, changed)
        changed_cells = copy.deepcopy(cells)
        changed_cells[0]['schedules'][0]['rows'][0]['latentDisplayed'] = [55, 10]
        with self.assertRaises(ValueError):
            module.assemble(changed_cells, paid)
        paid[1]['binding']['runId'] = 'different'
        with self.assertRaises(ValueError):
            module.assemble(cells, paid)


if __name__ == '__main__':
    unittest.main()
