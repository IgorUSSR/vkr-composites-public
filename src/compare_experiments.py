"""Численная проверка совпадения расчетов с локальным эталоном."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def compare(root, actual='colab'):
    folders = Path(root) / 'artifacts/model_experiments'
    original, repeated = folders / 'local', folders / actual
    summary = [json.loads((p / 'summary.json').read_text()) for p in (original, repeated)]
    for key in ('input_sha256', 'config_sha256', 'code_sha256', 'counts', 'feature_counts'):
        assert summary[0][key] == summary[1][key]
    assert all(not entry['test_evaluated'] for entry in summary)
    differences = {}
    for file in sorted(original.glob('*.csv')):
        a = pd.read_csv(file, float_precision='round_trip')
        b = pd.read_csv(repeated / file.name, float_precision='round_trip')
        excluded = [name for name in a if name == 'seconds' or name.endswith('_time')]
        a, b = a.drop(columns=excluded), b.drop(columns=excluded)
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-8, atol=1e-8)
        diff = (a.select_dtypes('number') - b.select_dtypes('number')).abs().to_numpy()
        differences[file.name] = float(np.nanmax(diff)) if diff.size else 0.0
    for task in summary[0]['selected']:
        for key in ('candidate', 'features', 'target_parameters', 'parameters', 'seed', 'best_epoch'):
            assert summary[0]['selected'][task].get(key) == summary[1]['selected'][task].get(key)
    result = {'environment': actual, 'numeric_tables': len(differences),
              'tolerance': {'rtol': 1e-8, 'atol': 1e-8}, 'max_abs_differences': differences,
              'test_evaluated': False}
    (repeated / 'comparison_with_local.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
