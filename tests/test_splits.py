"""Контроль CV на непоследовательных идентификаторах и защита от test в CV."""
import unittest
import numpy as np
import pandas as pd
from src.data_contract import make_split
from src.splits import validate_partition


class SplitsTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({'x': range(40)}, index=np.arange(10, 130, 3))
        self.train, self.test, _, self.folds = make_split(self.data)

    def test_seed_and_fold_membership_are_reproducible(self):
        train, test, _, folds = make_split(self.data)
        np.testing.assert_array_equal(train, self.train)
        np.testing.assert_array_equal(test, self.test)
        pd.testing.assert_frame_equal(folds, self.folds, check_exact=True)
        validate_partition(self.data.index, train, test, folds)

    def test_test_row_in_cv_is_rejected(self):
        folds = self.folds.copy()
        folds.loc[0, 'source_index'] = self.test[0]
        with self.assertRaises(ValueError):
            validate_partition(self.data.index, self.train, self.test, folds)

    def test_overlap_and_missing_validation_row_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_partition(self.data.index, self.train, np.r_[self.test, self.train[0]], self.folds)
        with self.assertRaises(ValueError):
            validate_partition(self.data.index, self.train, self.test, self.folds.iloc[1:])
