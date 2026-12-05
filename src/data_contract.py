"""Этап 0: проверка исходных данных, INNER JOIN и фиксация выборок."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

BP_COLUMNS = [
    'Соотношение матрица-наполнитель', 'Плотность, кг/м3',
    'модуль упругости, ГПа', 'Количество отвердителя, м.%',
    'Содержание эпоксидных групп,%_2', 'Температура вспышки, С_2',
    'Поверхностная плотность, г/м2', 'Модуль упругости при растяжении, ГПа',
    'Прочность при растяжении, МПа', 'Потребление смолы, г/м2',
]
NUP_COLUMNS = ['Угол нашивки, град', 'Шаг нашивки', 'Плотность нашивки']
TARGETS = [BP_COLUMNS[7], BP_COLUMNS[8], BP_COLUMNS[0]]
UNITS = ['не определено: массовое или объёмное отношение', 'кг/м³', 'ГПа',
         'массовый процент (по заголовку)', 'процент; суффикс _2 не расшифрован',
         '°C (по заголовку); суффикс _2 не расшифрован', 'г/м²', 'ГПа', 'МПа',
         'г/м²', 'градус', 'не указаны', 'не указаны']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_source(path, expected_columns, expected_hash):
    """Неизвестная редакция файла или нарушение контракта останавливают запуск."""
    if sha256(path) != expected_hash:
        raise ValueError(f'Контрольная сумма не совпадает: {path.name}')
    raw = pd.read_excel(path)
    if raw.columns.tolist() != ['Unnamed: 0'] + expected_columns:
        raise ValueError(f'Изменилась схема колонок: {path.name}')
    ids = raw.iloc[:, 0]
    if ids.isna().any() or not pd.api.types.is_integer_dtype(ids) or ids.duplicated().any():
        raise ValueError(f'Исходные индексы должны быть целыми, уникальными и непустыми: {path.name}')
    frame = raw.set_index('Unnamed: 0')
    frame.index.name = 'source_index'
    if not all(pd.api.types.is_numeric_dtype(t) for t in frame.dtypes):
        raise ValueError(f'Найдены нечисловые признаки: {path.name}')
    return frame


def quality(frame):
    return {
        'rows': len(frame), 'columns': len(frame.columns),
        'index_unique': bool(frame.index.is_unique),
        'missing_cells': int(frame.isna().sum().sum()),
        'infinite_cells': int(np.isinf(frame.to_numpy(dtype=float)).sum()),
        'duplicate_rows': int(frame.duplicated().sum()),
        'index_min': int(frame.index.min()), 'index_max': int(frame.index.max()),
    }


def make_split(frame, random_state=42):
    """Test не участвует в оценке моделей или настройке преобразований на этапе 0."""
    if frame.isna().any().any() or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError('Пропуски/бесконечности требуют отдельного решения до фиксации выборок')
    if frame.duplicated().any():
        raise ValueError('Обнаружены дубликаты: сначала требуется решить вопрос группового разбиения')
    train_ids, test_ids = train_test_split(frame.index.to_numpy(), test_size=0.30,
                                         random_state=random_state, shuffle=True)
    if set(train_ids) & set(test_ids) or set(train_ids) | set(test_ids) != set(frame.index):
        raise AssertionError('Нарушена целостность разбиения')
    membership = pd.DataFrame({'source_index': frame.index})
    membership['split'] = np.where(membership.source_index.isin(train_ids), 'train', 'test')
    # Сохранение порядка важно для полного повторения процедуры CV.
    folds = []
    cv = KFold(n_splits=10, shuffle=True, random_state=random_state)
    for fold, (_, validation_positions) in enumerate(cv.split(train_ids)):
        folds.extend({'source_index': int(train_ids[p]), 'validation_fold': fold}
                     for p in validation_positions)
    return train_ids, test_ids, membership, pd.DataFrame(folds)


def run(root, execution_environment='local', random_state=42):
    root = Path(root).resolve()
    raw = root / 'data/raw'
    out = root / 'artifacts/stage0' / execution_environment
    if execution_environment not in ('local', 'colab'):
        raise ValueError('Среда должна быть local или colab')
    expected = json.loads((root / 'config/source_hashes.json').read_text())
    bp = read_source(raw/'X_bp.xlsx', BP_COLUMNS, expected['X_bp.xlsx'])
    nup = read_source(raw/'X_nup.xlsx', NUP_COLUMNS, expected['X_nup.xlsx'])
    joined = bp.join(nup, how='inner', sort=False, validate='one_to_one')
    if len(joined) < 15:
        raise ValueError('Недостаточно строк для разбиения и 10-fold CV')
    train_ids, test_ids, membership, folds = make_split(joined, random_state)
    out.mkdir(parents=True, exist_ok=True)
    membership.to_csv(out/'split_membership.csv', index=False)
    pd.DataFrame({'source_index': train_ids}).to_csv(out/'train_indices.csv', index=False)
    pd.DataFrame({'source_index': test_ids}).to_csv(out/'test_indices.csv', index=False)
    folds.to_csv(out/'cv_folds.csv', index=False)
    joined.to_csv(out/'joined.csv', index=True)
    dictionary = pd.DataFrame({
        'column': joined.columns, 'unit': UNITS,
        'dtype': [str(t) for t in joined.dtypes],
        'missing': joined.isna().sum().to_numpy(),
        'unique_values': joined.nunique().to_numpy(),
        'min_observed': joined.min().to_numpy(),
        'max_observed': joined.max().to_numpy(),
        'negative_values': (joined < 0).sum().to_numpy(),
        'role': ['цель одной из трёх задач' if c in TARGETS else 'кандидат во входы' for c in joined.columns],
    })
    dictionary.to_csv(out/'field_dictionary.csv', index=False)
    versions = {name: importlib.metadata.version(name) for name in
                ['numpy', 'pandas', 'scikit-learn', 'scipy', 'openpyxl']}
    passport = {
        'execution_environment': execution_environment,
        'python': platform.python_version(), 'platform': platform.platform(),
        'versions': versions, 'source_sha256': expected,
        'sources': {'X_bp.xlsx': quality(bp), 'X_nup.xlsx': quality(nup)},
        'joined': quality(joined),
        'excluded_bp_indices': [int(x) for x in bp.index.difference(nup.index)],
        'excluded_nup_indices': [int(x) for x in nup.index.difference(bp.index)],
        'split': {'random_state': random_state, 'test_size_requested': 0.30,
                  'train_rows': len(train_ids), 'test_rows': len(test_ids),
                  'test_fraction_actual': len(test_ids)/len(joined),
                  'shuffle': True, 'stratify': None},
        'cv': {'class': 'KFold', 'n_splits': 10, 'shuffle': True,
               'random_state': random_state, 'scope': 'train only'},
        'prior_exposure': 'Данные и тест ранее анализировались; эта выборка не объявляется полностью независимой.',
        'not_resolved': ['Определение отношения матрица–наполнитель',
                         'Единицы шага и плотности нашивки',
                         'Смысл суффиксов _2 и физический смысл исходного модуля упругости'],
        'models_trained': False,
    }
    passport['artifact_sha256'] = {p.name: sha256(p) for p in sorted(out.glob('*.csv'))}
    (out/'passport.json').write_text(json.dumps(passport, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = [f'# Паспорт данных — этап 0 ({execution_environment})', '',
             f'Python: {passport["python"]}.', '',
             f'INNER JOIN по исходному индексу: {len(joined)} строк, {len(joined.columns)} колонок.',
             f'Пропуски: {quality(joined)["missing_cells"]}; дубликаты строк: {quality(joined)["duplicate_rows"]}.',
             f'Train: {len(train_ids)}; test: {len(test_ids)}; random_state={random_state}.',
             '10-fold KFold определён только на train. Модели на этапе 0 не обучались.', '',
             'Из X_nup исключены индексы: '+str(passport['excluded_nup_indices'])+'.', '',
             passport['prior_exposure'], '', '## Открытые вопросы', '']
    lines.extend('- '+s for s in passport['not_resolved'])
    lines.extend(['', 'Оригинальные XLSX не изменялись. Масштабирование, удаление выбросов и отбор признаков не выполнялись.',
                  'Два модуля упругости сохранены как разные колонки. Для каждой задачи её цель исключается из входов; доступность остальных конечных свойств нужно обосновать отдельно.', ''])
    (out/'Паспорт_данных.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({k:passport[k] for k in ['execution_environment','joined','split','cv','models_trained']}, ensure_ascii=False, indent=2))
    print('STAGE0_OK')
    return passport


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--environment', choices=['local', 'colab'], default='local')
    parser.add_argument('--random-state', type=int, default=42)
    args = parser.parse_args()
    run(args.root, args.environment, args.random_state)
