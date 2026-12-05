"""Сводка MSE, MAE и MAPE по сохраненным прогнозам пунктов 14–17."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from src.baselines import metric_values


def report(root):
    base = root / 'artifacts/baselines/local'
    experiments = root / 'artifacts/model_experiments/local'
    threshold = json.loads((root / 'config/baselines.json').read_text())['mape_zero_threshold']
    baseline_predictions = {
        scope: pd.read_csv(base / name, float_precision='round_trip')
        for scope, name in [('train', 'train_predictions.csv'), ('oof', 'oof_predictions.csv')]
    }
    predictions = pd.read_csv(experiments / 'oof_predictions.csv', float_precision='round_trip')
    train_ids = pd.read_csv(root / 'artifacts/splits/local/train_indices.csv').source_index
    for table in [*baseline_predictions.values(), predictions]:
        np.testing.assert_array_equal(table.source_index, train_ids)
    units = {'modulus': 'ГПа', 'strength': 'МПа', 'ratio': 'исходная единица отношения'}
    rows = []

    def add(point, task, model, seed, scope, source, mse, metrics):
        rows.append(dict(point=point, task=task, model=model, seed=seed, scope=scope,
                         n=len(train_ids), unit=units[task], mse=mse, **metrics, source=source))

    def check_metrics(calculated, stored):
        for key, value in calculated.items():
            if key == 'mape_available':
                assert value == stored[key]
            else:
                np.testing.assert_allclose(value, stored[key], rtol=1e-12, atol=1e-12, equal_nan=True)

    names = ('rmse', 'mae', 'mape_percent', 'r2', 'mape_available')
    for row in pd.read_csv(base / 'metrics.csv').to_dict('records'):
        task, model = row['task'], row['model']
        scope = 'oof' if row['scope'] == 'oof_pooled' else 'train'
        table = baseline_predictions[scope]
        y, pred = table[f'{task}__true'], table[f'{task}__{model}']
        metrics = metric_values(y, pred, threshold)
        check_metrics(metrics, row)
        add(14, task, model, None, scope, f'{scope}_predictions', mean_squared_error(y, pred), metrics)

    for point, filename in [(15, 'screen.csv'), (16, 'tuned.csv'), (17, 'neural.csv')]:
        for row in pd.read_csv(experiments / filename).to_dict('records'):
            task, model, seed = row['task'], row['model'], row['seed']
            y, pred = predictions[f'{task}__true'], predictions[f'{task}__{model}__{seed}']
            metrics = metric_values(y, pred, threshold)
            check_metrics(metrics, {key: row[f'oof_{key}'] for key in names})
            add(point, task, model, seed, 'oof', 'oof_predictions',
                mean_squared_error(y, pred), metrics)
            train = {key: row[f'train_{key}'] for key in names}
            add(point, task, model, seed, 'train', filename, train['rmse'] ** 2, train)

    frame = pd.DataFrame(rows)
    assert len(frame) == 70 and not frame.duplicated(['point', 'task', 'model', 'seed', 'scope']).any()
    np.testing.assert_allclose(frame.mse, frame.rmse ** 2, rtol=1e-12)
    output = root / 'artifacts/reporting/Метрики_MSE_MAE_MAPE.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame


if __name__ == '__main__':
    result = report(Path.cwd())
    print(result.groupby(['point', 'scope']).size().to_string())
