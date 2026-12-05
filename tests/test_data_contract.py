"""Контроль воспроизводимости и остановки при нарушении контракта данных."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.data_contract import make_split, read_source, BP_COLUMNS


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({'x': np.arange(100)}, index=np.arange(1000, 1100))

    def test_split_and_cv_do_not_leak(self):
        train, test, membership, folds = make_split(self.frame)
        np.testing.assert_array_equal(train, make_split(self.frame)[0])
        self.assertFalse(set(train) & set(test))
        self.assertEqual(set(train) | set(test), set(self.frame.index))
        self.assertEqual(set(folds.source_index), set(train))
        self.assertEqual(len(folds), len(train))
        self.assertEqual(folds.validation_fold.nunique(), 10)
        self.assertEqual(len(test), 30)

    def test_duplicates_stop_split(self):
        self.frame.loc[1001] = self.frame.loc[1000]
        with self.assertRaisesRegex(ValueError, 'дубликаты'):
            make_split(self.frame)

    def test_changed_source_is_rejected(self):
        path = Path(__file__).resolve().parents[1]/'data/raw/X_bp.xlsx'
        with self.assertRaisesRegex(ValueError, 'Контрольная сумма'):
            read_source(path, BP_COLUMNS, 'incorrect')


if __name__ == '__main__':
    unittest.main()
