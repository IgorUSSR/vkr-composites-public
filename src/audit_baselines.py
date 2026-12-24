"""Проверка сохраненных базовых прогнозов и повторный расчет в отдельном каталоге."""

import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd

from src.baselines import run
from src.eda import digest


def audit(root):
    root = Path(root).resolve()
    local = root / 'artifacts/baselines/local'
    colab = root / 'artifacts/baselines/colab'
    saved = json.loads((local / 'summary.json').read_text())
    assert digest(root / 'config/baselines.json') == saved['config_sha256']
    assert digest(root / 'src/baselines.py') == saved['code_sha256']
    assert all(digest(local / name) == sha for name, sha in saved['artifact_sha256'].items())
    notebook = root / 'notebooks/04_Базовые_прогнозы_Colab.ipynb'
    cells = [cell for cell in json.loads(notebook.read_text())['cells'] if cell['cell_type'] == 'code']
    assert [cell['execution_count'] for cell in cells] == [1, 2, 3, 4]
    outputs = [output for cell in cells for output in cell['outputs']]
    assert not any(output['output_type'] == 'error' for output in outputs)
    output_text = '\n'.join(''.join(output.get('text', [])) for output in outputs)
    assert 'COLAB_BASELINES_VERIFIED' in output_text
    for filename, marker in [('summary.json', 'BASELINES_SUMMARY'),
                             ('comparison_with_local.json', 'BASELINES_COMPARISON')]:
        evidence = re.search(marker + r'_BEGIN\s*(.*?)\s*' + marker + '_END', output_text, re.S)
        assert json.loads(evidence.group(1)) == json.loads((colab / filename).read_text())
    cloud_summary = json.loads((colab / 'summary.json').read_text())
    comparison = json.loads((colab / 'comparison_with_local.json').read_text())
    assert comparison['tests_passed'] == 21 and comparison['all_equal']
    assert not cloud_summary['test_evaluated'] and not saved['test_evaluated']
    for field in ('input_sha256', 'code_sha256', 'config_sha256', 'features_per_task'):
        assert cloud_summary[field] == saved[field]
    with TemporaryDirectory() as directory:
        stage = Path(directory)
        for folder in ('config', 'src'):
            (stage / folder).symlink_to(root / folder, target_is_directory=True)
        (stage / 'artifacts').mkdir()
        for folder in ('preprocessing', 'splits', 'cleaning'):
            (stage / 'artifacts' / folder).symlink_to(root / 'artifacts' / folder, target_is_directory=True)
        rerun = run(stage)
        regenerated = stage / 'artifacts/baselines/local'
        csvs = sorted(local.glob('*.csv'))
        for file in csvs:
            pd.testing.assert_frame_equal(pd.read_csv(file), pd.read_csv(regenerated / file.name),
                                         check_exact=False, rtol=1e-10, atol=1e-10)
        assert all(not entry['criterion_passed'] for entry in rerun['comparison'])
    return {'local_csv_reproduced': len(csvs), 'local_artifact_hashes_verified': len(saved['artifact_sha256']),
            'saved_colab_executed_cells': len(cells), 'saved_colab_tests_passed': comparison['tests_passed'],
            'input_and_code_hashes_match_colab': True, 'train_rows': saved['train_rows'],
            'reserved_test_rows': saved['test_rows_reserved'], 'test_evaluated': False,
            'ridge_advantage_confirmed': False, 'colab_notebook_sha256': digest(notebook)}


if __name__ == '__main__':
    root = Path.cwd()
    result = audit(root)
    out = root / 'artifacts/model_experiments/audit/point14.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print('POINT14_AUDIT_OK', json.dumps(result, ensure_ascii=False))
