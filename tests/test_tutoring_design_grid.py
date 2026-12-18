"""Reject out-of-grid identities before any numerical task generation."""
import unittest
from src.design_validation import tutoring_design_grid, tutoring_design_grid_reference


class GridIdentityTest(unittest.TestCase):
    def test_reader_rejects_outside_grid(self):
        parameters = {'condition': 'C2', 'gap': 30, 'prior': 1, 'report': 4, 'fee': 99, 'budget': 125}
        with self.assertRaises(ValueError):
            tutoring_design_grid_reference.verify([], [], parameters, 'node')

    def test_generator_rejects_outside_grid(self):
        parameters = {'condition': 'C3', 'gap': 999, 'prior': 12, 'report': 1, 'fee': .1, 'budget': 125}
        recipe = {'schema': 'tutoring-design-grid-v1', 'C3': {'gap': [40], 'prior': [12],
                  'report': [1], 'fee': [.1], 'budget': [125]}}
        with self.assertRaises(ValueError):
            tutoring_design_grid.generate([], parameters, {}, recipe, 'node')
