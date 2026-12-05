"""Проверка сохраненных прогнозов, метрик и разделения выборок."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error

from src.baselines import load_training_bundle
from src.eda import digest


def verify(root, environment):
    root = Path(root)
    cfg = json.loads((root / 'config/baselines.json').read_text())
    plan = json.loads((root / 'config/model_experiments.json').read_text())
    train, original, _, labels, folds, test_ids, hashes = load_training_bundle(root, cfg)
    out = root / 'artifacts/model_experiments' / environment
    info = json.loads((out / 'summary.json').read_text())
    assert info['input_sha256'] == hashes and not info['test_evaluated']
    assert digest(root / 'config/model_experiments.json') == info['config_sha256']
    assert all(digest(root / 'src' / name) == sha for name, sha in info['code_sha256'].items())
    assert all(digest(out / name) == sha for name, sha in info['artifact_sha256'].items())
    oof = pd.read_csv(out / 'oof_predictions.csv', float_precision='round_trip')
    metrics = pd.read_csv(out / 'fold_metrics.csv', float_precision='round_trip')
    np.testing.assert_array_equal(oof.source_index, train.index)
    np.testing.assert_array_equal(oof.validation_fold, labels)
    assert not set(oof.source_index) & set(test_ids)
    assert len(metrics) == 260
    for task, spec in cfg['tasks'].items():
        np.testing.assert_array_equal(oof[task + '__true'], original[spec['target']])
    for row in metrics.itertuples(index=False):
        column = f'{row.task}__{row.model}__{row.seed}'
        _, valid = folds[row.fold]
        np.testing.assert_allclose(root_mean_squared_error(oof[row.task + '__true'].iloc[valid],
                                                          oof[column].iloc[valid]),
                                   row.rmse, rtol=1e-12, atol=1e-12)
    baseline = pd.read_csv(root / 'artifacts/baselines/local/oof_predictions.csv')
    for task in ('modulus', 'strength'):
        np.testing.assert_allclose(oof[f'{task}__ridge__42'], baseline[f'{task}__ridge'],
                                   rtol=1e-10, atol=1e-10)
    screen, tuned, neural = (pd.read_csv(out / f'{name}.csv') for name in ('screen', 'tuned', 'neural'))
    grid = pd.read_csv(out / 'grid_results.csv')
    assert (len(screen), len(tuned), len(neural), len(grid)) == (16, 4, 6, 16)
    for task in ('modulus', 'strength'):
        ranked = screen[screen.task.eq(task)].sort_values(['cv_rmse', 'model'])
        assert set(ranked.model.iloc[:2]) == set(tuned.loc[tuned.task.eq(task), 'family'])
        for row in tuned[tuned.task.eq(task)].itertuples(index=False):
            candidates = grid[grid.task.eq(task) & grid.family.eq(row.family)]
            assert len(candidates) == 4
            np.testing.assert_allclose(candidates.mean_test_rmse.min(), row.cv_rmse, rtol=1e-12)
    assert (info['selected']['ratio']['candidate']
            == neural.groupby('model').cv_rmse.mean().idxmin())
    membership = pd.read_csv(out / 'neural_membership.csv')
    learning = pd.read_csv(out / 'learning_curves.csv')
    groups = membership.groupby(['architecture', 'seed', 'outer_fold'])
    assert groups.ngroups == 66
    assert not set(membership.source_index) & set(test_ids)
    assert not membership.duplicated(['architecture', 'seed', 'outer_fold', 'source_index']).any()
    for (architecture, seed, fold), members in groups:
        assert set(members.source_index) == set(train.index)
        role = members.groupby('role').source_index.apply(set)
        assert role['fit'] and role['early_stop']
        expected = set(train.index[folds[fold][1]]) if fold < len(folds) else set()
        assert role.get('outer_validation', set()) == expected
        history = learning[(learning.architecture == architecture) & (learning.seed == seed)
                           & (learning.outer_fold == fold)]
        assert len(history) <= plan['neural']['max_epochs']
        assert history.best_epoch.unique().tolist() == [int(history.loc[history.stop_mse.idxmin(), 'epoch'])]
    return {'environment': environment, 'train_oof_rows': len(oof), 'fold_rmse_recalculated': len(metrics),
            'grid_candidates': len(grid), 'mlp_partitions_checked': groups.ngroups,
            'test_evaluated': False, 'point14_ridge_reproduced': True}


if __name__ == '__main__':
    import sys
    print('EXPERIMENTS_VERIFIED', json.dumps(verify(Path.cwd(), sys.argv[1]), ensure_ascii=False))
