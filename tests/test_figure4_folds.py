import unittest

from src.design_validation.figure4_folds import compute_fold, reduce_schedules
from src.design_validation.figure4_folds_reference import read_fold, read_schedules

PRICES = ('rho_0', 'rho_0.00001', 'rho_0.0001', 'rho_0.001',
          'rho_geometric_0.001_0.01', 'rho_0.01')


def rows(variant=0):
    return [{'replicateId': r, 'variant': variant, 'main': m,
             'latentDisplayed': [m + 10, 10], 'initialBudget': 100,
             'higherNeedShare': [str(m), '10'] if m not in (2, 4, 5, 6, 8, 10) else
             {2: ['1', '5'], 4: ['2', '5'], 5: ['1', '2'], 6: ['3', '5'], 8: ['4', '5'], 10: ['1', '1']}[m],
             'nonTie': True, 'status': 'complete', 'reason': None}
            for r in range(2, 12) for m in range(1, 11)]


class TestFigure4Folds(unittest.TestCase):
    def assert_fold_mapping(self, producer, reader):
        for key in ('variant', 'block', 'price', 'replicateIds', 'reason', 'rank', 'slope'):
            self.assertEqual(producer[key], reader[key], key)
        for p_key, r_key in (('nBeforeTies', 'beforeTies'), ('nAfterTies', 'nonTies'),
                             ('tieIDs', 'ties')):
            self.assertEqual(producer[p_key], reader[r_key], p_key)
        self.assertEqual(producer['defined'], reader['status'] == 'defined')

    def test_independent_pairwise_and_ties(self):
        data = rows()
        data[0].update(latentDisplayed=[10, 10], nonTie=False, status='exact_tie', reason='equal_true_needs')
        for price in PRICES:
            p = compute_fold(data, 0, 0, price)
            r = read_fold(data, variant=0, block=0, price=price)
            self.assert_fold_mapping(p, r)
            assert p['slope'] == r['slope']
            assert p['tieIDs'] == r['ties']
            assert p['nAfterTies'] == 99


    def test_undefined_and_nine_schedule_reduction(self):
        folds = [compute_fold(rows(v), v, 0, 'rho_0.001') for v in range(9)]
        assert reduce_schedules(folds)['defined']
        data = rows()
        for row in data:
            row.update(latentDisplayed=[10, 10], nonTie=False, status='exact_tie', reason='equal_true_needs')
        folds[0] = compute_fold(data, 0, 0, 'rho_0.001')
        reader = read_fold(data, variant=0, block=0, price='rho_0.001')
        self.assert_fold_mapping(folds[0], reader)
        assert reader['slope'] is None
        assert reduce_schedules(folds)['undefinedVariants'] == [0]
        assert reduce_schedules(folds)['sampleVariance'] is None


    def test_duplicate_and_bad_tie_rejected(self):
        data = rows()
        data[1] = data[0].copy()
        with self.assertRaises(ValueError):
            compute_fold(data, 0, 0, 'rho_0.001')
        with self.assertRaises(ValueError):
            read_fold(data, variant=0, block=0, price='rho_0.001')


    def test_explicit_replicates_and_no_implicit_first_shown(self):
        data = rows()
        for row in data:
            row['replicateId'] -= 1
        reps = list(range(1, 11))
        for price in PRICES:
            p = compute_fold(data, 0, 0, price, replicates=reps)
            r = read_fold(data, variant=0, block=0, price=price, replicates=reps)
            self.assert_fold_mapping(p, r)
            assert p['slope'] == r['slope'] == ['1', '100']
        with self.assertRaises(ValueError):
            compute_fold(data, 0, 0, 'rho_0.01')
        with self.assertRaises(ValueError):
            read_fold(data[:-1], variant=0, block=0, price='rho_0.01', replicates=reps)
        for row in data:
            row['higherNeedShare'] = ['1', '1']
        assert compute_fold(data, 0, 0, 'rho_0.01', replicates=reps)['slope'] == ['0', '1']


    def test_exact_sample_variance_and_reader_missing(self):
        folds = [compute_fold(rows(v), v, 0, 'rho_0') for v in range(9)]
        readers = [read_fold(rows(v), variant=v, block=0, price='rho_0') for v in range(9)]
        for i in range(9):
            folds[i]['slope'] = readers[i]['slope'] = [str(i), '1']
        assert reduce_schedules(folds) == read_schedules(readers) == {
            'defined': True, 'undefinedVariants': [], 'meanSlope': ['4', '1'],
            'sampleVariance': ['15', '2']}
        readers[2]['status'] = 'undefined'
        assert read_schedules(readers)['sampleVariance'] is None

    def test_tie_share_required_and_metadata_rejected(self):
        data = rows()
        data[0].update(latentDisplayed=[10, 10], nonTie=False, status='exact_tie', reason='equal_true_needs')
        del data[0]['higherNeedShare']
        for fn in (lambda: compute_fold(data, 0, 0, 'rho_0'),
                   lambda: read_fold(data, variant=0, block=0, price='rho_0')):
            with self.assertRaises(ValueError):
                fn()
        data[0]['higherNeedShare'] = None
        data[0]['reason'] = None
        for fn in (lambda: compute_fold(data, 0, 0, 'rho_0'),
                   lambda: read_fold(data, variant=0, block=0, price='rho_0')):
            with self.assertRaises(ValueError):
                fn()

    def test_sparse_roster_mapping_and_schedule_mismatch(self):
        reps = [3, 5, 8, 12, 17, 23, 30, 38, 47, 57]
        producers, readers = [], []
        for variant in range(9):
            data = rows(variant)
            for row in data:
                row['replicateId'] = reps[row['replicateId'] - 2]
            p = compute_fold(data, variant, 0, 'rho_0', replicates=reps[::-1])
            r = read_fold(data, variant=variant, block=0, price='rho_0', replicates=reps)
            self.assert_fold_mapping(p, r)
            self.assertEqual(p['replicateIds'], reps)
            producers.append(p)
            readers.append(r)
        self.assertEqual(reduce_schedules(producers), read_schedules(readers))
        producers[0]['replicateIds'] = list(range(3, 13))
        readers[0]['replicateIds'] = list(range(3, 13))
        with self.assertRaises(ValueError):
            reduce_schedules(producers)
        with self.assertRaises(ValueError):
            read_schedules(readers)

    def test_constant_gap_undefined_mapping(self):
        data = rows()
        for row in data:
            row['latentDisplayed'] = [11, 10]
        p = compute_fold(data, 0, 0, 'rho_0')
        r = read_fold(data, variant=0, block=0, price='rho_0')
        self.assert_fold_mapping(p, r)
        self.assertEqual(p['reason'], 'constant_non_tie_gap')
        self.assertEqual(p['rank'], 1)
