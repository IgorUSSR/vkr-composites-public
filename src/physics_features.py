"""Абляция физических прокси с фиксированными моделями на исходных блоках CV."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.baselines import load_training_bundle, metric_values
from src.data_contract import BP_COLUMNS, NUP_COLUMNS, sha256
from src.models import make_estimator
from src.neural import fit_network


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def feature_values(raw, features, group):
    """Формулы используют исходные величины только из разрешенных входов."""
    if group == 'base':
        return pd.DataFrame(index=raw.index)
    surface, resin, epoxy, angle = BP_COLUMNS[6], BP_COLUMNS[9], BP_COLUMNS[4], NUP_COLUMNS[0]
    groups = {'composition': [surface, resin], 'orientation': [surface, angle],
              'technology': [resin, epoxy]}
    active = list(groups) if group == 'combined' else [group]
    needed = {column for key in active for column in groups[key]}
    if not needed.issubset(features):
        raise ValueError('Производный признак требует недоступную колонку')
    result = {}
    for key in active:
        if key == 'composition':
            if not raw[surface].gt(0).all():
                raise ValueError('Неположительная поверхностная плотность')
            result['resin_surface_ratio'] = raw[resin] / raw[surface]
        elif key == 'orientation':
            if not raw[angle].isin([0, 90]).all():
                raise ValueError('Неожиданный угол')
            result['surface_at_angle_0'] = raw[surface] * raw[angle].eq(0)
        else:
            result['resin_epoxy_proxy'] = raw[resin] * raw[epoxy] / 100
    return pd.DataFrame(result, index=raw.index)


def augment(X, raw, features, group, fit, evaluate):
    extra = feature_values(raw, features, group).to_numpy(dtype=float)
    if extra.shape[1] == 0:
        return X[fit], X[evaluate]
    center = extra[fit].min(axis=0)
    span = np.ptp(extra[fit], axis=0)
    span[span == 0] = 1
    scaled = (extra - center) / span
    return np.column_stack([X[fit], scaled[fit]]), np.column_stack([X[evaluate], scaled[evaluate]])


def predict_fold(root, task, kind, params, X_fit, y_fit, X_valid, seed):
    if kind == 'mlp':
        settings = read_json(root / 'config/model_experiments.json')['neural']
        model, _, _, _, _ = fit_network(X_fit, y_fit, np.arange(len(y_fit)), [32, 16], seed, settings)
    else:
        model = make_estimator(kind, params, seed).fit(X_fit, y_fit)
    return model.predict(X_valid)


def run(root, out, cfg):
    base = read_json(root / 'config/baselines.json')
    data, original, scales, labels, folds, test_ids, input_hashes = load_training_bundle(root, base)
    models = root / 'artifacts/model_experiments/local'
    tuned = pd.read_csv(models / 'tuned.csv')
    dummy = pd.read_csv(root / 'artifacts/baselines/local/fold_metrics.csv')
    baseline_oof = pd.read_csv(root / 'artifacts/baselines/local/oof_predictions.csv', float_precision='round_trip')
    saved_oof = pd.read_csv(models / 'oof_predictions.csv', float_precision='round_trip')
    seed = cfg['feature_seed']
    predictions = pd.DataFrame({'source_index': data.index, 'validation_fold': labels})
    rows, fold_rows, registry = [], [], []
    assert not set(data.index) & set(test_ids)
    for task, spec in base['tasks'].items():
        features, target = spec['features'], spec['target']
        X, y = data[features].to_numpy(), data[target].to_numpy()
        scaler = scales[spec['target_parameters']]
        scale, offset = scaler['scale'][0], scaler['offset'][0]
        truth = original[target].to_numpy()
        predictions[task + '__true'] = truth
        dummy_rows = dummy[dummy.task.eq(task)].pivot(index='fold', columns='model', values='rmse')
        reference = float(dummy_rows[['dummy_mean', 'dummy_median']].mean().min())
        if task == 'ratio':
            families = [('mlp', {}, 'mlp_32_16')]
        else:
            winner = tuned[tuned.task.eq(task)].sort_values(['cv_rmse', 'family']).iloc[0]
            fixed = read_json(root / 'config/model_experiments.json')['screen'][winner.family]
            families = [(winner.family, {**fixed, **json.loads(winner.best_params)}, winner.model)]
            if task == 'strength':
                params = read_json(root / 'config/model_experiments.json')['screen']['extra_trees']
                families.append(('extra_trees', params, 'extra_trees'))
        for kind, params, reference_name in families:
            for group in ['base', *cfg['feature_groups']]:
                pred = np.full(len(y), np.nan)
                name = reference_name + '__' + group
                rmse_by_fold = []
                for fold, (fit, valid) in enumerate(folds):
                    X_fit, X_valid = augment(X, original, features, group, fit, valid)
                    result = predict_fold(root, task, kind, params, X_fit, y[fit], X_valid, seed)
                    pred[valid] = (result - offset) / scale
                    score = metric_values(truth[valid], pred[valid], base['mape_zero_threshold'])
                    rmse_by_fold.append(score['rmse'])
                    fold_rows.append(dict(task=task, model=name, fold=fold, n=len(valid), **score))
                assert np.isfinite(pred).all()
                if group == 'base':
                    np.testing.assert_allclose(pred, saved_oof[f'{task}__{reference_name}__{seed}'],
                                               rtol=1e-10, atol=1e-10)
                    base_folds = np.asarray(rmse_by_fold)
                else:
                    registry.append(dict(task=task, model=name, group=group, kind=kind, params=params, seed=seed))
                rmse_by_fold = np.asarray(rmse_by_fold)
                score = metric_values(truth, pred, base['mape_zero_threshold'])
                score['mse'] = score['rmse'] ** 2
                wins = int(np.sum(rmse_by_fold < base_folds - 1e-12))
                wins_dummy = int(np.sum(rmse_by_fold < dummy_rows.dummy_mean.to_numpy() - 1e-12))
                mean = float(rmse_by_fold.mean())
                rmse_dummy_oof = float(np.sqrt(np.mean((truth-baseline_oof[f'{task}__dummy_mean'])**2)))
                eligible = (group != 'base' and wins >= cfg['minimum_fold_wins']
                            and mean < base_folds.mean() and mean < reference
                            and wins_dummy >= cfg['minimum_fold_wins'] and score['rmse'] < rmse_dummy_oof)
                rows.append(dict(task=task, model=name, family=kind, group=group, cv_rmse=mean,
                                 delta_vs_base=mean-float(base_folds.mean()), delta_vs_dummy=mean-reference,
                                 wins_vs_base=wins, wins_vs_dummy_mean=wins_dummy, eligible=bool(eligible), **score))
                predictions[f'{task}__{name}'] = pred
    pd.DataFrame(rows).to_csv(out / 'ablation.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(out / 'fold_metrics.csv', index=False)
    predictions.to_csv(out / 'oof_predictions.csv', index=False)
    save_json(out / 'feature_candidates.json', registry)
    return pd.DataFrame(rows), registry
