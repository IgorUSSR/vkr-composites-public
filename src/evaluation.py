"""Сравнение регрессоров, GridSearchCV и нейросеть на сохраненных блоках train."""

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import make_scorer, root_mean_squared_error
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits

from src.baselines import load_training_bundle, metric_values, validate_tasks
from src.eda import digest
from src.models import make_estimator
from src.neural import fit_network


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def dump_checked(model, X, out, name):
    path = out / (name + '.joblib')
    joblib.dump(model, path, compress=3)
    np.testing.assert_allclose(joblib.load(path).predict(X), model.predict(X),
                               atol=1e-12, rtol=1e-12)
    return path.name


def summarize(task, name, seed, truth, predicted, fitted, folds, reference, threshold):
    fold_metrics = []
    for fold, (fit, valid) in enumerate(folds):
        fold_metrics.append({'task': task, 'model': name, 'seed': seed, 'fold': fold,
                             'n_fit_outer': len(fit), 'n_validation_outer': len(valid),
                             **metric_values(truth[valid], predicted[valid], threshold)})
    values = np.array([row['rmse'] for row in fold_metrics])
    mean = float(values.mean())
    oof = metric_values(truth, predicted, threshold)
    apparent = metric_values(truth, fitted, threshold)
    wins = int((values < reference['rmse_mean_folds']).sum())
    comparison = {'task': task, 'model': name, 'seed': seed, 'cv_rmse': mean,
                  'cv_rmse_sd': float(values.std(ddof=1)), 'wins_vs_dummy_mean': wins,
                  'delta_vs_best_dummy': mean - reference['best_mean_cv'],
                  'criterion_passed': bool(wins >= reference['minimum_wins']
                                           and mean < reference['best_mean_cv']
                                           and oof['rmse'] < reference['oof_rmse_mean'])}
    for prefix, metrics in [('oof', oof), ('train', apparent)]:
        comparison.update({prefix + '_' + key: value for key, value in metrics.items()})
    return comparison, fold_metrics


def run(root, environment):
    if environment not in ('local', 'colab'):
        raise ValueError('Неизвестная среда')
    root = Path(root).resolve()
    base = read_json(root / 'config/baselines.json')
    config_path = root / 'config/model_experiments.json'
    cfg = read_json(config_path)
    validate_tasks(base['tasks'])
    data, original, scales, fold_labels, folds, test_ids, input_hashes = load_training_bundle(root, base)
    assert not set(data.index) & set(test_ids)
    out = root / 'artifacts/model_experiments' / environment
    out.mkdir(parents=True, exist_ok=True)
    model_dir = out / 'models'
    model_dir.mkdir(exist_ok=True)
    baseline = root / 'artifacts/baselines/local'
    baseline_summary = read_json(baseline / 'summary.json')
    assert input_hashes == baseline_summary['input_sha256']
    for filename in ('fold_metrics.csv', 'metrics.csv', 'oof_predictions.csv'):
        assert digest(baseline / filename) == baseline_summary['artifact_sha256'][filename]
    base_folds = pd.read_csv(baseline / 'fold_metrics.csv')
    base_metrics = pd.read_csv(baseline / 'metrics.csv')
    base_oof = pd.read_csv(baseline / 'oof_predictions.csv', float_precision='round_trip')
    np.testing.assert_array_equal(base_oof.source_index, data.index)
    np.testing.assert_array_equal(base_oof.validation_fold, fold_labels)
    predictions = pd.DataFrame({'source_index': data.index, 'validation_fold': fold_labels})
    screened, tuned, neural, fold_rows, parameters, grids, histories, memberships = ([] for _ in range(8))
    raw_grids = []
    selected = {}
    counts = {'screen_cv': 0, 'screen_full_train': 0, 'grid_cv': 0, 'grid_refit': 0,
              'grid_oof_repeat': 0, 'neural_outer': 0, 'neural_final': 0}
    seed = cfg['random_state']
    threshold = base['mape_zero_threshold']

    for task, spec in base['tasks'].items():
        X, y = data[spec['features']].to_numpy(), data[spec['target']].to_numpy()
        scale = scales[spec['target_parameters']]
        factor, offset = scale['scale'][0], scale['offset'][0]
        truth = original[spec['target']].to_numpy()
        np.testing.assert_allclose(truth, (y - offset) / factor, rtol=1e-12, atol=1e-12)
        predictions[task + '__true'] = truth
        dummy = base_folds.loc[base_folds.task.eq(task)].pivot(index='fold', columns='model', values='rmse')
        pooled = base_metrics.loc[base_metrics.task.eq(task) & base_metrics.scope.eq('oof_pooled')]
        reference = {
            'rmse_mean_folds': dummy.dummy_mean.to_numpy(),
            'best_mean_cv': float(dummy[['dummy_mean', 'dummy_median']].mean().min()),
            'oof_rmse_mean': float(pooled.loc[pooled.model.eq('dummy_mean'), 'rmse'].iloc[0]),
            'minimum_wins': cfg['minimum_fold_wins'],
        }

        def report(model_name, random_seed, prediction, apparent, seconds):
            result, metrics = summarize(task, model_name, random_seed, truth,
                                        (prediction - offset) / factor, (apparent - offset) / factor,
                                        folds, reference, threshold)
            result.update({'unit': spec['unit'], 'seconds': seconds,
                           'cv_rmse_dummy_mean': float(dummy.dummy_mean.mean()),
                           'cv_rmse_dummy_median': float(dummy.dummy_median.mean())})
            fold_rows.extend(metrics)
            predictions[task + '__' + model_name + '__' + str(random_seed)] = (prediction - offset) / factor
            return result

        def cv_predict(estimator):
            predicted = np.full(len(y), np.nan)
            for fit, valid in folds:
                predicted[valid] = clone(estimator).fit(X[fit], y[fit]).predict(X[valid])
            assert np.isfinite(predicted).all()
            return predicted

        if task != 'ratio':
            task_screen = []
            for family, options in cfg['screen'].items():
                start = perf_counter()
                model = make_estimator(family, options, seed)
                predicted = cv_predict(model)
                model.fit(X, y)
                counts['screen_cv'] += len(folds)
                counts['screen_full_train'] += 1
                row = report(family, seed, predicted, model.predict(X), perf_counter() - start)
                parameters.append({'task': task, 'model': family, 'parameters': model.get_params()})
                task_screen.append(row)
            task_screen.sort(key=lambda row: (row['cv_rmse'], row['model']))
            screened.extend(task_screen)
            finalists = task_screen[:cfg['finalists_per_task']]
            task_tuned = []
            for row in finalists:
                family = row['model']
                start = perf_counter()
                scorer = make_scorer(root_mean_squared_error, greater_is_better=False)
                search = GridSearchCV(make_estimator(family, cfg['screen'][family], seed),
                                      cfg['grids'][family], scoring=scorer, cv=folds, n_jobs=1,
                                      return_train_score=True, error_score='raise')
                search.fit(X, y)
                table = pd.DataFrame(search.cv_results_)
                raw = table.copy()
                raw.insert(0, 'family', family)
                raw.insert(0, 'task', task)
                raw_grids.append(raw)
                for column in table.columns:
                    if column.endswith(('_test_score', '_train_score')) and not column.startswith('rank_'):
                        multiplier = 1 / factor if column.startswith('std_') else -1 / factor
                        table[column] = table[column].astype(float) * multiplier
                table = table.rename(columns={key: key.replace('_score', '_rmse')
                                               for key in table if key.endswith('_score')})
                table.insert(0, 'family', family)
                table.insert(0, 'task', task)
                grids.append(table)
                counts['grid_cv'] += len(folds) * len(table)
                counts['grid_refit'] += 1
                best = search.best_estimator_
                predicted = cv_predict(best)
                counts['grid_oof_repeat'] += len(folds)
                result = report(family + '_tuned', seed, predicted, best.predict(X), perf_counter() - start)
                np.testing.assert_allclose(result['cv_rmse'], -search.best_score_ / factor, rtol=1e-11)
                result.update({'family': family, 'best_params': json.dumps(search.best_params_, sort_keys=True)})
                task_tuned.append((result, best))
            task_tuned.sort(key=lambda pair: (pair[0]['cv_rmse'], pair[0]['family']))
            tuned.extend(row for row, _ in task_tuned)
            winner, estimator = task_tuned[0]
            selected[task] = {
                'candidate': winner['model'], 'cv_rmse': winner['cv_rmse'],
                'model_file': dump_checked(estimator, X, model_dir, task),
                'features': spec['features'], 'target': spec['target'],
                'target_parameters': spec['target_parameters'],
                'parameters': estimator.get_params(),
                'dummy_reference_remains': not winner['criterion_passed'],
            }
            print(task, 'screen', task_screen[0]['model'], 'grid', winner['model'], flush=True)
            continue

        settings = cfg['neural']
        fit_models = {}
        for name, hidden in settings['architectures'].items():
            for random_seed in settings['seeds']:
                start = perf_counter()
                predicted = np.full(len(y), np.nan)
                for fold, (available, valid) in enumerate(folds + [(np.arange(len(y)), None)]):
                    model, epoch, history, fit, stop = fit_network(X, y, available, hidden, random_seed, settings)
                    assert not np.intersect1d(fit, stop).size
                    assert set(np.concatenate((fit, stop))) == set(available)
                    if valid is not None:
                        assert not np.intersect1d(np.concatenate((fit, stop)), valid).size
                        predicted[valid] = model.predict(X[valid])
                        counts['neural_outer'] += 1
                    else:
                        fit_models[name, random_seed] = (model, epoch, len(fit), len(stop))
                        counts['neural_final'] += 1
                    for item in history:
                        histories.append({'architecture': name, 'seed': random_seed, 'outer_fold': fold,
                                          'best_epoch': epoch, **item})
                    for role, indices in [('fit', fit), ('early_stop', stop), ('outer_validation', valid)]:
                        if indices is not None:
                            memberships.extend({'architecture': name, 'seed': random_seed, 'outer_fold': fold,
                                                'role': role, 'source_index': idx} for idx in data.index[indices])
                assert np.isfinite(predicted).all()
                result = report(name, random_seed, predicted, model.predict(X), perf_counter() - start)
                result.update({'final_best_epoch': epoch, 'final_fit_rows': len(fit), 'final_stop_rows': len(stop)})
                neural.append(result)
        neural_frame = pd.DataFrame(neural)
        arch_means = neural_frame.groupby('model').cv_rmse.mean()
        best_arch = min(arch_means.index, key=lambda name: (arch_means[name], name))
        export_seed = settings['export_seed']
        best_net, epoch, n_fit, n_stop = fit_models[best_arch, export_seed]
        selected[task] = {'candidate': best_arch, 'mean_cv_rmse_over_seeds': float(arch_means[best_arch]),
                          'seed': export_seed, 'best_epoch': epoch, 'fit_rows': n_fit, 'stop_rows': n_stop,
                          'model_file': dump_checked(best_net, X, model_dir, task),
                          'features': spec['features'], 'target': spec['target'],
                          'target_parameters': spec['target_parameters'],
                          'hidden_layer_sizes': settings['architectures'][best_arch]}
        for (name, random_seed), (net, _, _, _) in fit_models.items():
            dump_checked(net, X, model_dir, f'{name}_{random_seed}')
        print(task, 'architecture', best_arch, flush=True)

    errors = predictions[['source_index', 'validation_fold']].copy()
    for column in predictions.columns[2:]:
        if not column.endswith('__true'):
            target = column.split('__', 1)[0] + '__true'
            errors[column] = predictions[column] - predictions[target]
    for filename, frame in {
        'screen.csv': pd.DataFrame(screened), 'tuned.csv': pd.DataFrame(tuned),
        'grid_cv_results_raw.csv': pd.concat(raw_grids, ignore_index=True),
        'oof_errors.csv': errors,
        'grid_results.csv': pd.concat(grids, ignore_index=True),
        'neural.csv': pd.DataFrame(neural), 'fold_metrics.csv': pd.DataFrame(fold_rows),
        'oof_predictions.csv': predictions, 'learning_curves.csv': pd.DataFrame(histories),
        'neural_membership.csv': pd.DataFrame(memberships),
    }.items():
        frame.to_csv(out / filename, index=False)
    write_json(out / 'screen_parameters.json', parameters)
    assert all(digest(root / name) == sha for name, sha in input_hashes.items())
    assert not set(predictions.source_index) & set(test_ids)
    assert counts == {'screen_cv': 160, 'screen_full_train': 16, 'grid_cv': 160, 'grid_refit': 4,
                      'grid_oof_repeat': 40, 'neural_outer': 60, 'neural_final': 6}
    summary = {'environment': environment, 'python': platform.python_version(),
               'versions': {name: importlib.metadata.version(name) for name in
                            ('numpy', 'pandas', 'scikit-learn', 'catboost', 'scipy')},
               'config_sha256': digest(config_path), 'input_sha256': input_hashes,
               'code_sha256': {name: digest(root / 'src' / name) for name in
                               ('evaluation.py', 'models.py', 'neural.py', 'baselines.py')},
               'counts': counts, 'selected': selected, 'train_rows': len(data),
               'test_rows_reserved': len(test_ids), 'test_evaluated': False,
               'feature_counts': {task: len(spec['features']) for task, spec in base['tasks'].items()}}
    summary['artifact_sha256'] = {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob('*'))
                                  if p.is_file() and p.name not in ('summary.json', 'comparison_with_local.json')}
    write_json(out / 'summary.json', summary)
    print('MODEL_EXPERIMENTS_OK', environment, flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--environment', choices=['local', 'colab'], default='local')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(Path.cwd(), args.environment)
