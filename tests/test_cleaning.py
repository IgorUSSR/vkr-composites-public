"""Проверки рисков удаления наблюдений, а не чисел конкретного датасета."""
import unittest
import pandas as pd
from src.cleaning import clean_iqr, physical_check


class CleaningTests(unittest.TestCase):
    def test_rare_angle_does_not_remove_valid_rows(self):
        d = pd.DataFrame({'x': [1.]*9+[2.], 'Угол нашивки, град': [0.]*9+[90.]})
        # Все x одинаковы: редкий угол остается и при нулевом IQR.
        d['x'] = 1.
        clean, _, mask = clean_iqr(d)
        self.assertEqual(len(clean), 10)
        self.assertEqual(clean['Угол нашивки, град'].unique().tolist(), [0., 90.])
        self.assertNotIn('Угол нашивки, град', mask.columns)

    def test_cleaning_is_one_pass_not_recursive(self):
        d = pd.DataFrame({'x': [0., 1., 2., 3., 4., 5., 10., 100.],
                          'Угол нашивки, град': [0.]*4+[90.]*4}, index=range(10, 18))
        saved = d.copy(deep=True)
        clean, _, _ = clean_iqr(d)
        self.assertNotIn(17, clean.index)
        self.assertIn(16, clean.index)  # 10 станет крайностью только после пересчета.
        again, _, _ = clean_iqr(clean)
        self.assertNotIn(16, again.index)
        pd.testing.assert_frame_equal(d, saved, check_exact=True)

    def test_ambiguous_percent_and_stitch_zero_are_review_only(self):
        d = pd.DataFrame({'density': [1., -1.], 'Количество отвердителя, м.%': [150., 80.],
                          'Шаг нашивки': [0., 2.]}, index=[11, 12])
        cfg = {'physical_positive_columns': ['density'], 'physical_nonnegative_columns': [],
               'review_only': {'Количество отвердителя, м.%': 'greater_than_100',
                               'Шаг нашивки': 'equal_to_zero'}}
        _, violations, reviews = physical_check(d, cfg)
        self.assertEqual(violations.source_index.tolist(), [12])
        self.assertEqual(reviews.source_index.tolist(), [11, 11])


if __name__ == '__main__':
    unittest.main()
