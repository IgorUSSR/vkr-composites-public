"""Автоматические контроли PH, запуск: python src/test_ph.py"""
from pathlib import Path
import json, hashlib
import numpy as np, pandas as pd
b=Path(__file__).resolve().parent.parent
r=b/'results'
assert hashlib.sha256((b/'input/X_bp.xlsx').read_bytes()).hexdigest()=='14b6a82bdc7511c15a8e58397cf42855e9ffa51baa289b8253cec288dca812c8'
assert hashlib.sha256((b/'input/X_nup.xlsx').read_bytes()).hexdigest()=='1c7aa1be64596020f5621ca72f0d0de43d2dc689ca48ff2229bb393f1e08cb52'
a=pd.read_csv(r/'PH01_grid_provenance.csv')
assert a.groupby('angle_xlsx').in_xlsx.sum().to_dict()=={0:19,90:20}
assert a.query('angle_xlsx==0 and in_xlsx==False')[['step','density']].values.tolist()==[[4,47]]
assert a.query('angle_xlsx==90').source_index.tolist()==list(range(20,40))
mat=pd.read_csv(r/'PH06_орлов_таблица8_толщина.csv')
assert len(mat)==20 and np.isclose(mat.thickness_mm.mean(),3.5875)
assert all(pd.read_csv(r/'PH06_spacing_contrasts.csv').delta_h_70_minus_47_mm<0)
d=pd.read_csv(r/'PH08_physical_scenarios_rows.csv')
assert len(d)==1000 and d.source_index.is_unique and d.source_index.min()==40 and d.source_index.max()==1039
assert d.groupby('angle_xlsx').size().tolist()==[500,500]
assert d.groupby('angle_xlsx').both_in_published_ranges.sum().tolist()==[189,341]
assert int(d.exact_pair.sum())==0 and bool(d.both_positive.all())
assert pd.read_csv(r/'PH09_predictive_models.csv').shape[0]==8
assert pd.read_csv(r/'PH09_predictive_envelopes.csv').shape[0]==40
assert abs(json.loads((r/'PH09_rank_dependence.json').read_text())['maxstat_permutation_p']-0.2913)<1e-7
print('OK: 11 контролей входов, сетки, табл. 8, сценариев и моделей PH')
