"""Обратимость, константы, категории и контроль происхождения данных."""
from pathlib import Path
import json
import tempfile
import unittest

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from src.preprocessing import apply_saved, encode_angle, load_cleaned, scaler_record


class PreprocessingTests(unittest.TestCase):
    def test_saved_scaler_restores_constant_and_negative_values(self):
        data = pd.DataFrame({'constant': [5., 5., 5.], 'x': [-7., 0., 14.]}, index=[8, 3, 20])
        scaler = MinMaxScaler().fit(data)
        record = json.loads(json.dumps(scaler_record(scaler, data.columns)))
        transformed = apply_saved(data, record)
        self.assertEqual(transformed['constant'].tolist(), [0., 0., 0.])
        self.assertEqual(record['constant_columns'], ['constant'])
        restored = apply_saved(transformed, record, inverse=True)
        pd.testing.assert_frame_equal(data, restored, rtol=1e-12, atol=1e-12)

    def test_reordered_columns_and_nonfinite_input_are_rejected(self):
        data = pd.DataFrame({'x': [0., 1.], 'y': [3., 4.]})
        record = scaler_record(MinMaxScaler().fit(data), data.columns)
        with self.assertRaises(ValueError):
            apply_saved(data[['y', 'x']], record)
        data.loc[0, 'x'] = float('inf')
        with self.assertRaises(ValueError):
            apply_saved(data, record)

    def test_unknown_angle_is_rejected_and_categories_are_reversible(self):
        raw = pd.Series([90, 0, 90], index=[5, 1, 9])
        pd.testing.assert_series_equal(encode_angle(raw).map({0: 0, 1: 90}), raw)
        with self.assertRaises(ValueError):
            encode_angle(pd.Series([0, 45, 90]))

    def test_modified_cleaned_file_stops_before_transform(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); folder = root/'artifacts/cleaning/local'
            folder.mkdir(parents=True)
            (folder/'cleaned.csv').write_text('source_index,x\n1,20\n')
            with self.assertRaises(ValueError):
                load_cleaned(root, {'cleaned_sha256': 'unapproved'})
