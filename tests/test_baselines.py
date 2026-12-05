"""Проверки границ OOF, утечек цели, масштаба метрик и сохраненных моделей."""
import json
import unittest
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from src.baselines import (metric_values, model_record, oof_predict,
                           predict_record, validate_tasks)
from src.data_contract import BP_COLUMNS, TARGETS
from src.preprocessing import apply_saved


class BaselineTests(unittest.TestCase):
    def test_oof_dummy_does_not_use_heldout_targets(self):
        X = pd.DataFrame({'x': [1., 2., 3., 4.]}, index=[10, 31, 44, 62])
        y = pd.Series([0., 0., 0., 100.], index=X.index)
        folds = [([2, 3], [0, 1]), ([0, 1], [2, 3])]
        result = oof_predict(DummyRegressor(), X, y, folds)
        np.testing.assert_array_equal(result, [50., 50., 0., 0.])

    def test_overlap_or_incomplete_oof_is_rejected(self):
        X = pd.DataFrame({'x': range(4)}); y = pd.Series(range(4))
        with self.assertRaises(ValueError):
            oof_predict(DummyRegressor(), X, y, [([0, 1], [1, 2])])
        with self.assertRaises(ValueError):
            oof_predict(DummyRegressor(), X, y, [([0, 1], [2, 3])])

    def test_final_properties_and_source_index_are_rejected_as_inputs(self):
        tasks = {k: {'target': t, 'features': [BP_COLUMNS[1]]}
                 for k,t in zip(['modulus', 'strength', 'ratio'], TARGETS)}
        validate_tasks(tasks)
        tasks['modulus']['features'].append(TARGETS[1])
        with self.assertRaises(ValueError): validate_tasks(tasks)
        tasks['modulus']['features'] = ['source_index']
        with self.assertRaises(ValueError): validate_tasks(tasks)

    def test_saved_model_and_original_scale_predictions(self):
        X = pd.DataFrame({'x': [0., .2, .6, 1.]})
        y = pd.Series([.1, .3, .5, .8])
        for name, model in [('ridge', Ridge(alpha=1., solver='svd')), ('dummy_mean', DummyRegressor())]:
            model.fit(X,y); record = json.loads(json.dumps(model_record(model,name,X.columns)))
            np.testing.assert_allclose(predict_record(X,record), model.predict(X), rtol=1e-12,atol=1e-12)
        record = {'columns': ['target'], 'scale': [.01], 'offset': [-1.]}
        raw = apply_saved(pd.DataFrame({'target': [0., 1.]}), record, inverse=True).target
        self.assertEqual(metric_values(raw, [100., 100.])['rmse'], np.sqrt(5000.))

    def test_mape_is_percent_and_zero_target_is_not_silently_dropped(self):
        self.assertAlmostEqual(metric_values([10.,20.],[11.,22.])['mape_percent'],10.)
        result = metric_values([0.,1.],[1.,1.])
        self.assertFalse(result['mape_available']); self.assertTrue(np.isnan(result['mape_percent']))
        self.assertAlmostEqual(result['mae'],.5)
