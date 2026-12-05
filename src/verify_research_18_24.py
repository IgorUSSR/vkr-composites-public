"""Проверки сохраненных результатов и сопоставление сред."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from src.data_contract import sha256


def table(path):
    return pd.read_csv(path,float_precision='round_trip')


def verify(root, env):
    out=root/'artifacts/research_18_24'/env
    manifest=json.loads((out/'run_manifest.json').read_text())
    for name,expected in manifest['files'].items():
        assert sha256(out/name)==expected
    lock=json.loads((out/'freeze.json').read_text())
    receipt=json.loads((out/'24_evaluation/evaluation_receipt.json').read_text())
    assert receipt['freeze_sha256']==sha256(out/'freeze.json')
    assert receipt['selected']==lock['selected']
    expected=set(table(root/'artifacts/splits/local/test_indices.csv').source_index)
    predictions=table(out/'24_evaluation/predictions.csv')
    metrics=table(out/'24_evaluation/metrics.csv')
    assert len(metrics)==153
    assert not predictions.duplicated(['point','task','model','seed','scope','source_index']).any()
    np.testing.assert_allclose(predictions.actual-predictions.prediction,predictions.residual)
    for _,g in predictions[predictions.scope.eq('test')].groupby(['point','task','model','seed']):
        assert set(g.source_index)==expected and len(g)==281
    np.testing.assert_allclose(metrics.mse,metrics.rmse**2,rtol=1e-12)
    groups=table(out/'18_features/ablation.csv')
    assert len(groups)==20
    bounds=table(out/'19_structure/scan.csv')
    null=table(out/'19_structure/scan_null.csv').iloc[:,0].to_numpy()
    np.testing.assert_allclose((1+(null[:,None]>=bounds.score.to_numpy()).sum(axis=0))/(len(null)+1),
                               bounds.p_global_max)
    assert len(table(out/'20_dependence/pair_effects.csv'))==468
    assert len(table(out/'21_permutation/target_permutation_scores.csv'))==3000
    assert len(table(out/'22_generator/generator_holdout.csv'))==13
    assert len(table(out/'23_controls/control_predictions_summary.csv'))==450
    return dict(models=51,metrics=153,test_rows=281,feature_configurations=20,
                pair_tests=468,target_permutations=999,control_configurations=450)


def compare(root):
    a,b=[root/'artifacts/research_18_24'/e for e in ('local','colab')]
    files=[
        '18_features/ablation.csv','18_features/fold_metrics.csv','18_features/oof_predictions.csv',
        '19_structure/scan.csv','19_structure/scan_null.csv','19_structure/segments.csv',
        '20_dependence/pair_effects.csv','20_dependence/global_dependence.csv',
        '21_permutation/target_permutation.csv','21_permutation/target_permutation_scores.csv',
        '24_evaluation/metrics.csv','24_evaluation/predictions.csv',
    ]
    delta={}
    for f in files:
        x,y=table(a/f),table(b/f)
        pd.testing.assert_frame_equal(x,y,check_exact=False,rtol=1e-8,atol=1e-8)
        values=(x.select_dtypes('number')-y.select_dtypes('number')).abs()
        delta[f]=float(values.max().max())
    for item in ('registry','selected'):
        ref,now=[json.loads((p/'freeze.json').read_text())[item] for p in (a,b)]
        if item=='selected':
            ref,now=list(ref.values()),list(now.values())
        for r,s in zip(ref,now,strict=True):
            np.testing.assert_allclose(r.pop('cv_rmse'),s.pop('cv_rmse'),rtol=1e-8,atol=1e-8)
            assert r==s
    u,v=[table(p/'22_generator/generator_holdout.csv') for p in (a,b)]
    assert u.column.tolist()==v.column.tolist()
    gen=float((u.holdout_ks-v.holdout_ks).abs().max())
    cf=[table(p/'23_controls/control_comparison.csv') for p in (a,b)]
    pd.testing.assert_frame_equal(cf[0].iloc[:,:4],cf[1].iloc[:,:4])
    control=float((cf[0].rmse_gain_median-cf[1].rmse_gain_median).abs().max())
    return dict(numeric_csv=len(files),max_abs_diff=max(delta.values()),by_file=delta,
                generator_same_families=int((u.family==v.family).sum()),generator_columns=len(u),
                generator_holdout_ks_max_abs_difference=gen,
                control_rmse_gain_median_max_abs_difference=control)


if __name__=='__main__':
    root=Path.cwd()
    env=sys.argv[1]
    result=verify(root,env)
    if env=='colab':
        result['comparison']=compare(root)
    print('RESEARCH_18_24_VERIFIED',json.dumps(result,ensure_ascii=False,allow_nan=False))
