"""Парные проверки по пунктам 26.2 и 26.3."""
import argparse
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from threadpoolctl import threadpool_limits

from src.modeling import predict_fold, regression_scores
from src.settings import MODEL_CONFIG, SOURCE_HASHES, TASKS, TUNED


SEEDS = (42, 17, 2026)
PERMUTATION_SEEDS = (701, 702, 703)


def read_originals(path):
    with ZipFile(path) as archive:
        names = {Path(name).name: name for name in archive.namelist()}
        frames = {}
        for name, expected in SOURCE_HASHES.items():
            blob = archive.read(names[name])
            assert sha256(blob).hexdigest() == expected, name
            frames[name] = pd.read_excel(BytesIO(blob), index_col=0)
    bp, nup = frames['X_bp.xlsx'], frames['X_nup.xlsx']
    for frame, size in ((bp, 1023), (nup, 1040)):
        np.testing.assert_array_equal(frame.index, np.arange(size))
        assert np.isfinite(frame.to_numpy()).all()
    return bp, nup


def candidates(task):
    screen = MODEL_CONFIG['screen']
    models = {'mean': {}, 'median': {}, 'ridge': screen['ridge']}
    if task == 'ratio':
        models['catboost'] = screen['catboost']
        models.update(dict.fromkeys(MODEL_CONFIG['neural']['architectures'], {}))
    else:
        models['extra_trees'] = screen['extra_trees']
        models.update({name + '_tuned': params for name, params in TUNED[task].items()})
    return models


def evaluate(bp, nup, experiment, seed, fold, train, test, mapping, variant, predictions, membership):
    assert train.is_unique and test.is_unique and train.intersection(test).empty
    ids = train.append(test)
    n_train = len(train)
    source = mapping.reindex(ids)
    data = bp.loc[ids]
    if mapping.notna().any():
        assert source.notna().all() and source.is_unique
        data = data.join(nup.loc[source.to_numpy()].set_axis(ids), validate='one_to_one')
    membership.append(pd.DataFrame({
        'experiment': experiment, 'seed': seed, 'fold': fold, 'variant': variant,
        'index_bp': ids, 'index_nup': source.to_numpy(), 'partition': ['train'] * n_train + ['test'] * len(test),
    }))
    for task, spec in TASKS.items():
        features = data.columns.intersection(spec['features'], sort=False)
        # Порядок совпадает с формальной постановкой.
        features = [name for name in spec['features'] if name in features]
        assert spec['target'] not in features
        X = data[features].to_numpy(dtype=float)
        y = data[spec['target']].to_numpy(dtype=float)
        for model, params in candidates(task).items():
            pred = predict_fold(X, y, np.arange(n_train), np.arange(n_train, len(y)), model, params, seed)
            assert np.isfinite(pred).all()
            predictions.append(pd.DataFrame({
                'experiment': experiment, 'seed': seed, 'fold': fold, 'variant': variant,
                'task': task, 'model': model, 'index_bp': test,
                'actual': y[n_train:], 'prediction': pred,
            }))


def summarize(predictions):
    keys = ['experiment', 'seed', 'variant', 'task', 'model']
    assert not predictions.duplicated(keys + ['index_bp']).any()
    rows = []
    for key, frame in predictions.groupby(keys, sort=False):
        rows.append(dict(zip(keys, key)) | {'n': len(frame)} | regression_scores(
            frame.actual.to_numpy(), frame.prediction.to_numpy()))
    metrics = pd.DataFrame(rows)
    dummy = metrics[metrics.model.isin(['mean', 'median'])]
    baseline = dummy.groupby(keys[:-1]).RMSE.min().rename('best_dummy_RMSE')
    metrics = metrics.join(baseline, on=keys[:-1])
    metrics['gain_pct'] = 100 * (1 - metrics.RMSE / metrics.best_dummy_RMSE)

    comparison_rows = []
    specs = [
        ('cutoff_cv', 'key_late', ['key_early_plus']),
        ('join_holdout', 'key', ['position', 'perm_701', 'perm_702', 'perm_703', 'bp_only']),
    ]
    for experiment, reference, variants in specs:
        pair_keys = ['seed', 'fold', 'task', 'model', 'index_bp']
        data = predictions[predictions.experiment == experiment].set_index(pair_keys)
        ref = data[data.variant == reference].sort_index()
        for variant in variants:
            other = data[data.variant == variant].sort_index()
            pd.testing.assert_index_equal(ref.index, other.index)
            np.testing.assert_array_equal(ref.actual, other.actual)
            if experiment == 'join_holdout':
                constants = ref.index.get_level_values('model').isin(['mean', 'median'])
                np.testing.assert_array_equal(ref.prediction[constants], other.prediction[constants])
            pair = pd.DataFrame({
                'sq_ref': (ref.actual - ref.prediction) ** 2,
                'sq_other': (other.actual - other.prediction) ** 2,
            })
            for (seed, task, model), frame in pair.groupby(level=['seed', 'task', 'model']):
                a, b = np.sqrt(frame.mean())
                comparison_rows.append(dict(experiment=experiment, seed=seed, task=task, model=model,
                                            reference=reference, variant=variant, n=len(frame),
                                            RMSE_reference=a, RMSE_variant=b, delta_RMSE=b-a))
    return metrics, pd.DataFrame(comparison_rows)


def run(source, output):
    bp, nup = read_originals(source)
    late = bp.index[23:]
    early = bp.index[:23]
    key = pd.Series(bp.index, index=bp.index)
    position = pd.Series(nup.index[40:], index=late)
    assert (position - position.index == 17).all()
    # Для общей области обе привязки используют поздние наблюдения X_nup.
    common = late.intersection(nup.index[40:])
    assert len(late) == 1000 and common.equals(pd.RangeIndex(40, 1023))
    key_common = key.loc[common]
    variants = {'key': key_common, 'position': position.loc[common], 'bp_only': pd.Series(np.nan, index=common)}
    for seed in PERMUTATION_SEEDS:
        variants[f'perm_{seed}'] = pd.Series(np.random.default_rng(seed).permutation(key_common), index=common)

    predictions, membership = [], []
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            for fold, (train, test) in enumerate(KFold(10, shuffle=True, random_state=seed).split(late)):
                evaluate(bp, nup, 'cutoff_cv', seed, fold, late[train], late[test],
                         key, 'key_late', predictions, membership)
                evaluate(bp, nup, 'cutoff_cv', seed, fold, late[train].append(early), late[test],
                         key, 'key_early_plus', predictions, membership)
            print(f'26.2, CV, seed {seed}: готово', flush=True)
        train, test = train_test_split(late, test_size=0.30, random_state=42)
        assert (len(train), len(test)) == (700, 300)
        evaluate(bp, nup, 'position_holdout', 42, -1, train, test, position, 'position', predictions, membership)
        for seed in SEEDS:
            train, test = train_test_split(common, test_size=0.30, random_state=seed)
            assert (len(train), len(test)) == (688, 295)
            for variant, mapping in variants.items():
                evaluate(bp, nup, 'join_holdout', seed, -1, train, test, mapping, variant, predictions, membership)
            print(f'26.3, общий тест, seed {seed}: готово', flush=True)
    predictions = pd.concat(predictions, ignore_index=True)
    metrics, differences = summarize(predictions)
    folds = pd.concat(membership, ignore_index=True)
    # Каждый тест содержит один и тот же набор целей во всех сопоставляемых вариантах.
    assert len(predictions) == 208980
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output/'predictions.csv', index=False)
    metrics.to_csv(output/'metrics.csv', index=False)
    differences.to_csv(output/'paired_differences.csv', index=False)
    folds.to_csv(output/'split_membership.csv', index=False)
    for name, mapping in {'position_1000':position, **variants}.items():
        mapping.rename('index_nup').to_csv(output/f'mapping_{name}.csv', index_label='index_bp')
    config = {'models': {task: candidates(task) for task in TASKS}, 'tasks': TASKS,
              'neural': MODEL_CONFIG['neural'], 'split_seeds': SEEDS, 'permutation_seeds': PERMUTATION_SEEDS,
              'input_sha256': SOURCE_HASHES,
              'versions': {'python': sys.version.split()[0]} | {
                  name: version(name) for name in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'catboost',
                                                  'openpyxl', 'threadpoolctl')}}
    (output/'run.json').write_text(json.dumps(config, ensure_ascii=False, indent=2))
    print(f'{len(predictions)} прогнозов, {len(metrics)} строк метрик, {len(differences)} сравнений', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
