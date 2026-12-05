"""Пункт 14: фиксированные входы, постоянные прогнозы и Ridge на train/CV."""
from pathlib import Path
import argparse
import importlib.metadata
import json
import platform

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             r2_score, root_mean_squared_error)

from src.data_contract import BP_COLUMNS, NUP_COLUMNS, TARGETS
from src.eda import digest
from src.preprocessing import apply_saved, write_json
from src.splits import validate_partition

MODELS = ['dummy_mean', 'dummy_median', 'ridge']


def validate_tasks(tasks):
    """Две конечные характеристики не используются как входы ни одной задачи."""
    expected = {'modulus': TARGETS[0], 'strength': TARGETS[1], 'ratio': TARGETS[2]}
    vocabulary = BP_COLUMNS+NUP_COLUMNS
    if set(tasks) != set(expected):
        raise ValueError('Требуются три отдельные задачи')
    for key, target in expected.items():
        spec = tasks[key]; features = spec['features']
        forbidden = set(TARGETS[:2]+[target, 'source_index', 'Unnamed: 0'])
        if (spec['target'] != target or not features or len(features) != len(set(features))
                or set(features)-set(vocabulary) or set(features) & forbidden):
            raise ValueError('Недопустимые входы или утечка цели: '+key)


def make_model(name, config):
    if name == 'dummy_mean': return DummyRegressor(strategy='mean')
    if name == 'dummy_median': return DummyRegressor(strategy='median')
    if name == 'ridge': return Ridge(**config['ridge'])
    raise ValueError('Неизвестная модель')


def oof_predict(model, X, y, fold_positions):
    """В каждой итерации модель заново обучается только на ее fit-строках."""
    if not X.index.equals(y.index):
        raise ValueError('Не совпадают индексы X/y')
    result = np.full(len(X), np.nan); coverage = np.zeros(len(X), dtype=int)
    for fit, valid in fold_positions:
        fit, valid = np.asarray(fit), np.asarray(valid)
        if len(fit) == 0 or len(valid) == 0 or set(fit) & set(valid):
            raise ValueError('Пустой или пересекающийся блок CV')
        estimator = clone(model).fit(X.iloc[fit], y.iloc[fit])
        result[valid] = estimator.predict(X.iloc[valid])
        coverage[valid] += 1
    if not np.all(coverage == 1) or not np.isfinite(result).all():
        raise ValueError('OOF не покрывает каждую строку ровно один раз')
    return result


def metric_values(y, prediction, zero_threshold=1e-8):
    y, prediction = np.asarray(y), np.asarray(prediction)
    available = bool(np.all(np.abs(y) > zero_threshold))
    return {'rmse': float(root_mean_squared_error(y, prediction)),
            'mae': float(mean_absolute_error(y, prediction)),
            'r2': float(r2_score(y, prediction, force_finite=False)),
            'mape_percent': float(100*mean_absolute_percentage_error(y, prediction)) if available else np.nan,
            'mape_available': available}


def model_record(estimator, name, features):
    record = {'model': name, 'features': list(features), 'output_scale': 'normalized_target'}
    if name == 'ridge':
        record.update({'coef': estimator.coef_.tolist(), 'intercept': float(estimator.intercept_)})
    else:
        record['constant'] = float(estimator.constant_.ravel()[0])
    return record


def predict_record(X, record):
    if X.columns.tolist() != record['features']:
        raise ValueError('Не совпадает порядок входов сохраненной модели')
    if record['model'] == 'ridge':
        return X.to_numpy()@np.asarray(record['coef'])+record['intercept']
    return np.full(len(X), record['constant'])


def load_training_bundle(root, config):
    """Численные расчеты ниже получают только train. Test используется как список ID."""
    root = Path(root)
    normal = root/'artifacts/preprocessing/local'
    split = root/'artifacts/splits/local'
    approved = {normal/'normalized.csv': config['normalized_sha256'],
                root/'artifacts/cleaning/local/cleaned.csv': config['cleaned_sha256']}
    approved.update({split/name: sha for name, sha in config['split_sha256'].items()})
    for path, expected in approved.items():
        if digest(path) != expected:
            raise ValueError('Изменился утвержденный вход: '+str(path.name))
    n_summary = json.loads((normal/'summary.json').read_text())
    parameters = {}
    for spec in config['tasks'].values():
        name = spec['target_parameters']; path = normal/'parameters'/name
        if digest(path) != n_summary['artifact_sha256']['parameters/'+name]:
            raise ValueError('Изменились параметры цели')
        parameters[name] = json.loads(path.read_text())
    train_ids = pd.read_csv(split/'train_indices.csv').source_index.to_numpy()
    test_ids = pd.read_csv(split/'test_indices.csv').source_index.to_numpy()
    folds = pd.read_csv(split/'cv_folds.csv')
    table = pd.read_csv(normal/'normalized.csv', index_col='source_index', float_precision='round_trip')
    validate_partition(table.index, train_ids, test_ids, folds)
    data = table.loc[train_ids].copy()
    original_train = pd.read_csv(root/'artifacts/cleaning/local/cleaned.csv',
                                 index_col='source_index', float_precision='round_trip').loc[train_ids].copy()
    if len(data) != 655 or len(test_ids) != 281 or not np.isfinite(data.to_numpy()).all():
        raise ValueError('Нарушены размеры или содержимое train')
    fold_labels = folds.set_index('source_index').validation_fold.loc[train_ids].to_numpy()
    positions = [(np.flatnonzero(fold_labels != k), np.flatnonzero(fold_labels == k)) for k in range(10)]
    approved_hashes = {str(p.relative_to(root)): h for p,h in approved.items()}
    return data, original_train, parameters, fold_labels, positions, test_ids, approved_hashes


def run(root, environment='local'):
    if environment not in ('local', 'colab'): raise ValueError('Неизвестная среда')
    root = Path(root).resolve(); cfg_path = root/'config/baselines.json'
    config = json.loads(cfg_path.read_text()); validate_tasks(config['tasks'])
    if (config['scope'] != 'train_and_saved_10fold_cv_only' or config['test_evaluation']
            or config['models'] != MODELS or config['ridge'] != {'alpha': 1., 'solver': 'svd', 'fit_intercept': True}):
        raise ValueError('Изменился зафиксированный протокол базовых моделей')
    data, original, parameters, fold_labels, positions, test_ids, input_hashes = load_training_bundle(root, config)
    out = root/'artifacts/baselines'/environment; out.mkdir(parents=True, exist_ok=True)
    oof = pd.DataFrame({'source_index': data.index, 'validation_fold': fold_labels})
    train = pd.DataFrame({'source_index': data.index})
    errors = oof.copy()
    metrics, fold_metrics, fitted, roles, diagnostics = [], [], [], [], []
    for task, spec in config['tasks'].items():
        features, target = spec['features'], spec['target']
        X, y = data[features], data[target]
        record = parameters[spec['target_parameters']]
        def original_scale(values):
            frame = pd.DataFrame({target: values}, index=data.index)
            return apply_saved(frame, record, inverse=True)[target].to_numpy()
        truth = original_scale(y.to_numpy())
        np.testing.assert_allclose(truth, original[target].to_numpy(), rtol=1e-12, atol=1e-12)
        if np.std(truth) == 0: raise ValueError('Константная цель требует отдельного протокола')
        oof[task+'__true'] = truth; train[task+'__true'] = truth
        diagnostics.append({'task': task, 'unit': spec['unit'], 'n_train': len(truth),
                            'mean': float(np.mean(truth)), 'std_ddof1': float(np.std(truth, ddof=1)),
                            'min': float(np.min(truth)), 'max': float(np.max(truth)),
                            'relative_std_percent': float(100*np.std(truth, ddof=1)/abs(np.mean(truth))),
                            'min_abs_target': float(np.min(np.abs(truth)))})
        for c in data:
            roles.append({'task': task, 'column': c,
                          'role': 'target' if c == target else 'input' if c in features else 'excluded_final_property',
                          'input_availability': config['availability_assumption'] if c in features else '',
                          'note': config['ambiguous_modulus_note'] if c == BP_COLUMNS[2] else ''})
        for name in MODELS:
            estimator = make_model(name, config)
            predicted = original_scale(oof_predict(estimator, X, y, positions))
            oof[task+'__'+name] = predicted
            errors[task+'__'+name+'__error'] = predicted-truth
            for fold, (fit_pos, valid_pos) in enumerate(positions):
                fold_metrics.append({'task': task, 'model': name, 'fold': fold,
                                     'n_fit': len(fit_pos), 'n_validation': len(valid_pos),
                                     **metric_values(truth[valid_pos], predicted[valid_pos], config['mape_zero_threshold'])})
            estimator.fit(X, y)
            normalized_train_prediction = estimator.predict(X)
            saved = model_record(estimator, name, features)
            saved.update({'task': task, 'target': target, 'target_parameters': spec['target_parameters'],
                           'n_fit': len(X), 'fit_scope': 'train only',
                           'alpha': config['ridge']['alpha'] if name == 'ridge' else None})
            reloaded = json.loads(json.dumps(saved, ensure_ascii=False))
            np.testing.assert_allclose(predict_record(X, reloaded), normalized_train_prediction, rtol=1e-12, atol=1e-12)
            fitted.append(saved)
            prediction = original_scale(normalized_train_prediction)
            train[task+'__'+name] = prediction
            for scope, values in [('oof_pooled', predicted), ('train_apparent', prediction)]:
                metrics.append({'task': task, 'model': name, 'scope': scope, 'n': len(truth),
                                'unit': spec['unit'], **metric_values(truth, values, config['mape_zero_threshold'])})
    fold_frame, metric_frame = pd.DataFrame(fold_metrics), pd.DataFrame(metrics)
    summaries = []
    for (task, name), rows in fold_frame.groupby(['task', 'model'], sort=False):
        item = {'task': task, 'model': name, 'folds': len(rows)}
        for m in ['rmse', 'mae', 'r2', 'mape_percent']:
            item[m+'_mean'] = rows[m].mean(); item[m+'_std_ddof1'] = rows[m].std(ddof=1)
        summaries.append(item)
    cv = pd.DataFrame(summaries); comparisons = []
    for task in config['tasks']:
        f = fold_frame[fold_frame.task.eq(task)].pivot(index='fold', columns='model', values='rmse')
        c = cv[cv.task.eq(task)].set_index('model')
        m = metric_frame[metric_frame.task.eq(task) & metric_frame.scope.eq('oof_pooled')].set_index('model')
        wins = int((f['ridge'] < f['dummy_mean']).sum())
        passed = bool(wins >= config['stability_criterion']['minimum_fold_wins']
                      and c.loc['ridge', 'rmse_mean'] < c.loc[['dummy_mean', 'dummy_median'], 'rmse_mean'].min()
                      and m.loc['ridge', 'rmse'] < m.loc['dummy_mean', 'rmse'])
        comparisons.append({'task': task, 'ridge_fold_wins_vs_mean': wins, 'folds': 10,
                            'cv_rmse_dummy_mean': c.loc['dummy_mean', 'rmse_mean'],
                            'cv_rmse_dummy_median': c.loc['dummy_median', 'rmse_mean'],
                            'cv_rmse_ridge': c.loc['ridge', 'rmse_mean'],
                            'relative_rmse_improvement_percent': 100*(1-c.loc['ridge','rmse_mean']/c.loc['dummy_mean','rmse_mean']),
                            'criterion_passed': passed,
                            'conclusion': 'Критерий преимущества выполнен' if passed else 'Критерий устойчивого преимущества не выполнен'})
    comparison = pd.DataFrame(comparisons)
    tables = {'oof_predictions.csv': oof, 'oof_errors.csv': errors,
              'train_predictions.csv': train, 'fold_metrics.csv': fold_frame,
              'metrics.csv': metric_frame, 'cv_summary.csv': cv,
              'ridge_vs_dummy.csv': comparison, 'feature_roles.csv': pd.DataFrame(roles),
              'target_diagnostics.csv': pd.DataFrame(diagnostics)}
    for filename, table in tables.items(): table.to_csv(out/filename, index=False)
    write_json(out/'fitted_models.json', fitted)
    write_json(out/'feature_specification.json', {'tasks': config['tasks'],
                 'features_frozen_for_baseline': True, 'production_availability_validated': False,
                 'availability_assumption': config['availability_assumption'],
                 'ambiguous_modulus_note': config['ambiguous_modulus_note']})
    assert not set(oof.source_index) & set(test_ids)
    for path, expected in input_hashes.items():
        if digest(root/path) != expected: raise AssertionError('Изменен исходный артефакт')
    summary = {'revision': config['revision'], 'environment': environment,
               'python': platform.python_version(),
               'versions': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib']},
               'config_sha256': digest(cfg_path), 'code_sha256': digest(root/'src/baselines.py'),
               'input_sha256': input_hashes, 'train_rows': len(data), 'test_rows_reserved': len(test_ids),
               'test_rows_used_for_model_fit_or_metrics': 0, 'test_evaluated': False,
               'features_per_task': {k: len(v['features']) for k,v in config['tasks'].items()},
               'models': MODELS, 'ridge_parameters': config['ridge'], 'random_state': 42,
               'cv': {'folds': 10, 'source': 'saved cv_folds.csv', 'scope': 'train only', 'fits': 90},
               'full_train_fits': len(fitted), 'oof_predictions_per_task_and_model': len(data),
               'primary_metric': config['primary_metric'], 'metrics_unit': 'original target units; MAPE percent',
               'comparison': comparisons,
               'invariants_checked': ['approved_inputs_hashes', 'target_columns_not_in_X',
                                      'test_not_in_model_fits_or_metrics', 'each_train_row_one_oof_prediction',
                                      'metrics_after_inverse_target', 'serialized_models_reloaded', 'upstream_unchanged'],
               'limitations': ['Предобработка всей таблицы выполнена до split; CV не независима от этого этапа.',
                               config['availability_assumption'], config['ambiguous_modulus_note'],
                               'Низкий R2 и отсутствие преимущества линейной модели не доказывают независимости или происхождения данных.'],
               'artifact_sha256': {p.name: digest(p) for p in sorted(out.iterdir())
                                   if p.suffix in ('.csv', '.json')
                                   and p.name not in ('summary.json', 'comparison_with_local.json')}}
    write_json(out/'summary.json', summary)
    print(json.dumps({k:summary[k] for k in ['environment', 'train_rows', 'test_rows_reserved',
          'test_evaluated', 'features_per_task', 'comparison']}, ensure_ascii=False, indent=2))
    print('BASELINES_OK')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--environment', choices=['local', 'colab'], default='local')
    args = parser.parse_args(); run(args.root, args.environment)
