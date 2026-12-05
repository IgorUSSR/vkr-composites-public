"""Пункт 13: фиксированное разбиение после нормализации, CV только на train."""
from pathlib import Path
import argparse
import importlib.metadata
import json
import platform

import numpy as np
import pandas as pd

from src.data_contract import make_split
from src.eda import ANGLE, digest
from src.preprocessing import write_json


def validate_partition(index, train_ids, test_ids, folds, n_splits=10):
    all_ids, train, test = set(index), set(train_ids), set(test_ids)
    if (len(train) != len(train_ids) or len(test) != len(test_ids)
            or train & test or train | test != all_ids):
        raise ValueError('Нарушена целостность train/test')
    if (set(folds.source_index) != train or folds.source_index.duplicated().any()
            or set(folds.validation_fold) != set(range(n_splits))):
        raise ValueError('CV должен покрывать только train, по одному validation на строку')
    for fold in range(n_splits):
        valid = set(folds.loc[folds.validation_fold.eq(fold), 'source_index'])
        if not valid or not train-valid or valid & test:
            raise ValueError('Пустой или некорректный блок CV')


def run(root, environment='local'):
    if environment not in ('local', 'colab'):
        raise ValueError('Неизвестная среда')
    root = Path(root).resolve()
    cfg = json.loads((root/'config/preparation.json').read_text())
    # Общая функция этапа 0 реализует именно этот протокол; новое разбиение от нового входа.
    if not (cfg['test_size'] == .30 and cfg['shuffle'] and cfg['stratify'] is None
            and cfg['random_state'] == 42 and cfg['cv_folds'] == 10
            and cfg['cv_shuffle'] and cfg['cv_random_state'] == 42):
        raise ValueError('Параметры изменились: требуется обновить протокол разбиения')
    source = root/'artifacts/preprocessing'/environment
    normalized_path = source/'normalized.csv'
    normal_summary = json.loads((source/'summary.json').read_text())
    if (digest(normalized_path) != normal_summary['artifact_sha256']['normalized.csv']
            or normal_summary['config_sha256'] != digest(root/'config/preparation.json')):
        raise ValueError('Изменился результат нормализации или конфигурация')
    frame = pd.read_csv(normalized_path, index_col='source_index', float_precision='round_trip')
    if len(frame) != cfg['expected_rows']:
        raise ValueError('Неожиданное количество строк')
    train_ids, test_ids, membership, folds = make_split(frame, random_state=cfg['random_state'])
    validate_partition(frame.index, train_ids, test_ids, folds, cfg['cv_folds'])
    # Повтор с тем же seed подтверждает воспроизводимость упорядоченных индексов и CV.
    again = make_split(frame, random_state=cfg['random_state'])
    np.testing.assert_array_equal(train_ids, again[0]); np.testing.assert_array_equal(test_ids, again[1])
    pd.testing.assert_frame_equal(folds, again[3], check_exact=True)
    out = root/'artifacts/splits'/environment
    out.mkdir(parents=True, exist_ok=True)
    membership['position_in_split'] = membership.source_index.map(
        {int(x): i for values in (train_ids, test_ids) for i, x in enumerate(values)})
    folds['position_in_train'] = folds.source_index.map({int(x): i for i, x in enumerate(train_ids)})
    sizes = folds.groupby('validation_fold').size().rename('validation_rows').reset_index()
    sizes['training_rows'] = len(train_ids)-sizes.validation_rows
    angles = frame[ANGLE].map({0: 0, 1: 90})
    if angles.isna().any():
        raise ValueError('Неизвестный код угла')
    counts = pd.DataFrame({'all_rows': angles.value_counts(),
                            'train_rows': angles.loc[train_ids].value_counts(),
                            'test_rows': angles.loc[test_ids].value_counts()}).fillna(0).astype(int).sort_index()
    counts.index.name = 'angle_degrees'
    if not (counts[['train_rows', 'test_rows']] > 0).all().all():
        raise AssertionError('Категория угла отсутствует в одной из выборок')
    for name, data, keep_index in [
        ('train_indices.csv', pd.DataFrame({'source_index': train_ids}), False),
        ('test_indices.csv', pd.DataFrame({'source_index': test_ids}), False),
        ('split_membership.csv', membership, False), ('cv_folds.csv', folds, False),
        ('fold_sizes.csv', sizes, False), ('angle_counts.csv', counts, True)]:
        data.to_csv(out/name, index=keep_index)
    summary = {'revision': cfg['revision'], 'environment': environment,
               'python': platform.python_version(), 'sklearn': importlib.metadata.version('scikit-learn'),
               'input_normalized_sha256': digest(normalized_path),
               'input_cleaned_sha256': normal_summary['cleaned_sha256'],
               'config_sha256': digest(root/'config/preparation.json'),
               'code_sha256': {p: digest(root/p) for p in ['src/splits.py', 'src/data_contract.py']},
               'rows': len(frame), 'train_rows': len(train_ids), 'test_rows': len(test_ids),
               'test_size_requested': cfg['test_size'], 'test_fraction_actual': len(test_ids)/len(frame),
               'random_state': cfg['random_state'], 'shuffle': True, 'stratify': None,
               'cv': {'n_splits': 10, 'shuffle': True, 'random_state': 42, 'scope': 'train only',
                      'validation_sizes': sizes.validation_rows.tolist()},
               'angle_counts': counts.reset_index().to_dict('records'),
               'invariants_checked': ['disjoint_train_test', 'complete_index_coverage',
                                       'no_test_in_cv', 'each_train_row_once_in_validation',
                                       'repeat_seed_order_exact', 'both_angle_categories_in_each_split'],
               'preprocessing_before_split': True, 'models_trained': False,
               'limitation': 'Статистическая очистка и MinMax рассчитаны до split. Это разбиение очищенной таблицы, не независимая проверка всей подготовки.',
               'artifact_sha256': {p.name: digest(p) for p in sorted(out.glob('*.csv'))}}
    write_json(out/'summary.json', summary)
    print(json.dumps({k: summary[k] for k in ['environment', 'rows', 'train_rows', 'test_rows',
          'random_state', 'cv', 'angle_counts']}, ensure_ascii=False, indent=2))
    print('SPLIT_OK')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--environment', choices=['local', 'colab'], default='local')
    args = parser.parse_args()
    run(args.root, args.environment)
