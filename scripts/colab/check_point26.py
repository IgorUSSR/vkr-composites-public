"""Сверка итоговой таблицы и двух сценариев формы приложения."""
from pathlib import Path
import json
import re

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

research = Path('artifacts/research_18_24/colab')
output = research/'24_evaluation'
actual = pd.read_csv(output/'metrics.csv', float_precision='round_trip')
saved = pd.read_csv('reference/metrics.csv', float_precision='round_trip')
pd.testing.assert_frame_equal(saved, actual, check_exact=False, rtol=1e-8, atol=1e-8)
delta = (actual.select_dtypes('number') - saved.select_dtypes('number')).abs().max().max()

selection = json.loads((output/'evaluation_receipt.json').read_text())['selected']
reference = json.loads(Path('reference/evaluation_receipt.json').read_text())['selected']
for task, record in selection.items():
    expected = reference[task]
    for key in ('point', 'model', 'seed', 'meets_baseline_criterion'):
        assert record[key] == expected[key], (task, key)
    np.testing.assert_allclose(record['cv_rmse'], expected['cv_rmse'], atol=1e-8, rtol=1e-8)

app = AppTest.from_file('app/streamlit_app.py', default_timeout=30).run()
assert not app.exception and not app.error and len(app.button) == 1
app.button[0].click().run()
assert not app.exception and not app.error and not app.warning and len(app.metric) == 2
assert all(re.fullmatch(r'-?\d+\.\d{2}', item.value) for item in app.metric)
example = {item.label: item.value for item in app.metric}
bundle = joblib.load('app/composite_models.joblib')
first = bundle['features'][0]
app.number_input[0].set_value(float(bundle['train_limits']['max'][first]) + 1)
app.button[0].click().run()
assert not app.exception and not app.error and len(app.warning) == 1 and len(app.metric) == 2
assert 'За диапазоном обучающей выборки' in app.warning[0].value
test = actual[actual.scope.eq('test') & actual.selected_by_cv]
print(json.dumps(dict(
    metric_rows=len(actual), max_absolute_numeric_difference=float(delta),
    model_selection_matches=True, streamlit_form_predictions=example,
    streamlit_warning=app.warning[0].value,
    test_rmse=dict(zip(test.task, test.rmse))), ensure_ascii=False, indent=2))
