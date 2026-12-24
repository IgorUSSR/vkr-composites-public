"""MinMax до разбиения и отдельное обратимое кодирование угла."""
from pathlib import Path
import argparse
import importlib.metadata
import json
import platform

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.data_contract import BP_COLUMNS, NUP_COLUMNS, TARGETS
from src.eda import ANGLE, digest, load_joined

TARGET_FILES = {TARGETS[0]: 'target_modulus.json', TARGETS[1]: 'target_strength.json',
                TARGETS[2]: 'target_ratio.json'}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def load_cleaned(root, config):
    root = Path(root)
    path = root/'artifacts/cleaning/local/cleaned.csv'
    if digest(path) != config['cleaned_sha256']:
        raise ValueError('Изменилась очищенная таблица; требуется новая редакция протокола')
    data = pd.read_csv(path, index_col='source_index', float_precision='round_trip')
    if (len(data) != config['expected_rows'] or not data.index.is_unique
            or data.columns.tolist() != BP_COLUMNS+NUP_COLUMNS
            or not np.isfinite(data.to_numpy()).all()):
        raise ValueError('Нарушена схема очищенной таблицы')
    # Проверяется происхождение значений, включая оригинальные хеши обоих XLSX.
    original = load_joined(root)
    pd.testing.assert_frame_equal(data, original.loc[data.index], check_exact=True)
    return data


def scaler_record(scaler, columns):
    """Хранятся обученные коэффициенты; повторного fit при загрузке нет."""
    return {'class': 'MinMaxScaler', 'columns': list(columns), 'feature_range': [0., 1.],
            'clip': False, 'fit_scope': 'all_cleaned_rows_before_split',
            'n_samples_seen': int(scaler.n_samples_seen_),
            'data_min': scaler.data_min_.tolist(), 'data_max': scaler.data_max_.tolist(),
            'data_range': scaler.data_range_.tolist(),
            'scale': scaler.scale_.tolist(), 'offset': scaler.min_.tolist(),
            'constant_columns': [c for c, v in zip(columns, scaler.data_range_) if v == 0],
            'constant_policy': 'Константа обучающей таблицы переходит в 0; обратное преобразование восстанавливает исходное значение. Коэффициенты почти константных колонок сохраняются как вычислены sklearn.'}


def apply_saved(frame, record, inverse=False):
    """Применить сохраненные коэффициенты с контролем порядка колонок."""
    if frame.columns.tolist() != record['columns']:
        raise ValueError('Не совпадает порядок колонок преобразования')
    values = frame.to_numpy(dtype=float, copy=True)
    if not np.isfinite(values).all():
        raise ValueError('Преобразование требует конечных числовых значений')
    scale, offset = np.asarray(record['scale']), np.asarray(record['offset'])
    result = (values-offset)/scale if inverse else values*scale+offset
    return pd.DataFrame(result, index=frame.index.copy(), columns=frame.columns.copy())


def encode_angle(values):
    if values.isna().any() or not values.isin([0, 90]).all():
        raise ValueError('Неизвестная категория угла; автоматическое кодирование запрещено')
    return values.map({0: 0, 90: 1}).astype('int64')


def run(root, environment='local'):
    if environment not in ('local', 'colab'):
        raise ValueError('Неизвестная среда')
    root = Path(root).resolve()
    cfg_path = root/'config/preparation.json'
    config = json.loads(cfg_path.read_text())
    if (config['feature_range'] != [0, 1] or config['clip']
            or config['fit_scope'] != 'all_cleaned_rows_before_split'
            or config['angle_encoding'] != {'0': 0, '90': 1}):
        raise ValueError('Изменился согласованный порядок или способ масштабирования')
    data = load_cleaned(root, config)
    saved = data.copy(deep=True)
    out = root/'artifacts/preprocessing'/environment
    params = out/'parameters'
    params.mkdir(parents=True, exist_ok=True)
    base_columns = [c for c in data if c not in TARGETS+[ANGLE]]
    groups = {'candidate_inputs.json': base_columns}
    groups.update({filename: [target] for target, filename in TARGET_FILES.items()})
    normalized, restored = data.astype(float).copy(), data.astype(float).copy()
    parameter_files, records = [], {}
    for filename, columns in groups.items():
        scaler = MinMaxScaler(feature_range=(0, 1), copy=True, clip=False)
        scaled = pd.DataFrame(scaler.fit_transform(data[columns]), index=data.index, columns=columns)
        record = scaler_record(scaler, columns)
        write_json(params/filename, record)
        # Проверка именно записанных и перечитанных параметров.
        reread = json.loads((params/filename).read_text())
        pd.testing.assert_frame_equal(apply_saved(data[columns], reread), scaled, check_exact=True)
        normalized[columns] = scaled
        restored[columns] = apply_saved(scaled, reread, inverse=True)
        for c in columns:
            j = columns.index(c)
            records[c] = {k: record[k][j] for k in ['data_min', 'data_max', 'data_range', 'scale', 'offset']}
        parameter_files.append(filename)
    normalized[ANGLE] = encode_angle(data[ANGLE])
    restored[ANGLE] = normalized[ANGLE].map({0: 0, 1: 90})
    write_json(params/'angle_encoder.json', {'column': ANGLE, 'raw_unit': 'градусы',
               'mapping': config['angle_encoding'], 'unknown_category_policy': 'raise',
               'meaning': 'Бинарный код категории ориентации; не величина в градусах'})
    parameter_files.append('angle_encoder.json')
    error = (restored-data).abs().max()
    pd.testing.assert_frame_equal(restored, data, check_exact=False, check_dtype=False,
                                  rtol=config['roundtrip_rtol'], atol=config['roundtrip_atol'])
    pd.testing.assert_frame_equal(data, saved, check_exact=True)
    if not (normalized.ge(-1e-12).all().all() and normalized.le(1+1e-12).all().all()):
        raise AssertionError('Выход за ожидаемый диапазон с учетом округления')
    ranges = pd.DataFrame({'raw_min': data.min(), 'raw_max': data.max(),
                            'normalized_min': normalized.min(), 'normalized_max': normalized.max(),
                            'constant': data.nunique().eq(1)})
    ranges.index.name = 'column'
    roundtrip = pd.DataFrame({'column': data.columns, 'max_abs_error': error.to_numpy(),
                              'rtol': config['roundtrip_rtol'], 'atol': config['roundtrip_atol'],
                              'passed': True})
    angles = pd.DataFrame({'angle_degrees': data[ANGLE], 'angle_code': normalized[ANGLE]})
    normalized.to_csv(out/'normalized.csv')
    ranges.to_csv(out/'ranges.csv')
    roundtrip.to_csv(out/'roundtrip.csv', index=False)
    angles.to_csv(out/'angle_mapping.csv')
    # Проверка обратимости повторяется после сериализации самой таблицы CSV.
    reread = pd.read_csv(out/'normalized.csv', index_col='source_index', float_precision='round_trip')
    pd.testing.assert_frame_equal(reread, normalized, check_exact=True)
    schema = {'source_index_is_feature': False, 'columns_in_order': list(data.columns),
              'base_candidate_columns': base_columns, 'target_columns': TARGETS,
              'angle_column': ANGLE, 'normalized_values_unit': 'безразмерные',
              'column_headers': 'Оригинальные заголовки сохранены для сопоставления; указанные в них единицы относятся к исходным значениям.',
              'final_model_inputs_approved': False,
              'note': 'Раздельные scaler для трех целей не утверждают состав входов моделей. В зависимости от задачи отношение может стать входом при выборе признаков для базовых прогнозов.'}
    write_json(out/'schema.json', schema)
    summary = {'revision': config['revision'], 'environment': environment,
               'python': platform.python_version(),
               'versions': {m: importlib.metadata.version(m) for m in ['numpy', 'pandas', 'scikit-learn', 'matplotlib']},
               'source_sha256': {p.name: digest(p) for p in (root/'data/raw').glob('*.xlsx')},
               'cleaned_sha256': digest(root/'artifacts/cleaning/local/cleaned.csv'),
               'config_sha256': digest(cfg_path), 'code_sha256': digest(root/'src/preprocessing.py'),
               'rows': len(data), 'columns': len(data.columns), 'fit_scope': config['fit_scope'],
               'feature_range': config['feature_range'], 'clip': False,
               'base_continuous_candidates': len(base_columns), 'target_scalers': 3,
               'constant_columns': ranges.index[ranges['constant']].tolist(),
               'roundtrip_max_abs_error': float(error.max()), 'roundtrip_passed': True,
               'angle_mapping': config['angle_encoding'],
               'angle_counts': data[ANGLE].value_counts().sort_index().to_dict(),
               'parameter_files': parameter_files,
               'invariants_checked': ['originals_unchanged', 'cleaned_values_match_originals',
                                       'saved_coefficients_reloaded', 'roundtrip_passed',
                                       'csv_roundtrip_exact', 'index_preserved', 'no_clipping'],
               'split_performed_here': False, 'models_trained': False}
    summary['artifact_sha256'] = {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob('*'))
                                  if p.is_file() and p.name != 'summary.json'}
    write_json(out/'summary.json', summary)
    print(json.dumps({k: summary[k] for k in ['environment', 'rows', 'columns', 'fit_scope',
          'base_continuous_candidates', 'target_scalers', 'roundtrip_max_abs_error', 'roundtrip_passed']}, ensure_ascii=False, indent=2))
    print('NORMALIZATION_OK')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--environment', choices=['local', 'colab'], default='local')
    args = parser.parse_args()
    run(args.root, args.environment)
