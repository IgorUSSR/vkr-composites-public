"""Проверки границ IQR и сохранения исходных наблюдений."""
import unittest
import pandas as pd
from src.eda import iqr_candidates


class EdaTests(unittest.TestCase):
    def test_fence_equality_is_not_candidate(self):
        d = pd.DataFrame({'x': [-4., -1., 0., 1., 4.]})
        bounds, mask = iqr_candidates(d)
        self.assertEqual(bounds.loc['x', 'lower'], -4.)
        self.assertEqual(bounds.loc['x', 'upper'], 4.)
        self.assertFalse(mask.to_numpy().any())

    def test_multiple_cells_are_one_candidate_row(self):
        d = pd.DataFrame({'x': [0., 0., 0., 0., 4.],
                          'y': [0., 0., 0., 0., 8.]}, index=[10, 20, 30, 40, 50])
        saved = d.copy(deep=True)
        bounds, mask = iqr_candidates(d)
        self.assertEqual(int(mask.to_numpy().sum()), 2)
        self.assertEqual(int(mask.any(axis=1).sum()), 1)
        self.assertEqual(mask.index[mask.any(axis=1)].tolist(), [50])
        pd.testing.assert_frame_equal(d, saved, check_exact=True)

    def test_binary_angle_not_rare_by_definition(self):
        d = pd.DataFrame({'angle': [0., 0., 90., 90.]})
        _, mask = iqr_candidates(d)
        self.assertFalse(mask.to_numpy().any())


if __name__ == '__main__':
    unittest.main()
