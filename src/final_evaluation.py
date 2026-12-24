"""Фиксация решений по CV и однократная оценка заранее зафиксированных моделей."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from src.baselines import load_training_bundle, metric_values
from src.data_contract import sha256
from src.models import make_estimator
from src.neural import fit_network
from src.physics_features import augment, read_json, save_json


def freeze(root, out, cfg):
    path = out / 'freeze.json'
    if path.exists():
        raise FileExistsError('Решения уже зафиксированы')
    feature_dir = out/'18_features'
    orig = root/'artifacts/model_experiments/local'
    base = root/'artifacts/baselines/local'
    inputs = [
        root/'config/research_18_24.json', root/'config/model_experiments.json', root/'config/baselines.json',
        root/'src/final_evaluation.py', root/'src/physics_features.py',
        root/'src/models.py', root/'src/neural.py',
        feature_dir/'ablation.csv', feature_dir/'oof_predictions.csv', feature_dir/'feature_candidates.json',
        orig/'screen.csv', orig/'tuned.csv', orig/'neural.csv', orig/'oof_predictions.csv',
        base/'fold_metrics.csv', base/'ridge_vs_dummy.csv', base/'oof_predictions.csv',
    ]
    registry = []
    cfg_models = read_json(root/'config/model_experiments.json')
    cv = pd.read_csv(base/'fold_metrics.csv')
    ridge = pd.read_csv(base/'ridge_vs_dummy.csv').set_index('task')
    for (task,model), block in cv.groupby(['task','model']):
        args = read_json(root/'config/baselines.json')['ridge'] if model=='ridge' else {}
        registry.append(dict(point=14,task=task,model=model,kind=model,params=args,
                             group='base',seed=42,cv_rmse=float(block.rmse.mean()),
                             eligible=bool(model=='ridge' and ridge.loc[task,'criterion_passed'])))
    for point, filename in [(15,'screen.csv'),(16,'tuned.csv'),(17,'neural.csv')]:
        for row in pd.read_csv(orig/filename).to_dict('records'):
            kind = row['family'] if point == 16 else row['model']
            params = ({'hidden':cfg_models['neural']['architectures'][kind]} if point==17
                      else cfg_models['screen'][kind].copy())
            if point == 16:
                import json
                params.update(json.loads(row['best_params']))
            registry.append(dict(point=point,task=row['task'],model=row['model'],
                                 kind='mlp' if point==17 else kind,params=params,group='base',
                                 seed=row['seed'],cv_rmse=row['cv_rmse'],eligible=bool(row['criterion_passed'])))
    feature_rows = pd.read_csv(feature_dir/'ablation.csv').set_index(['task','model'])
    for row in read_json(feature_dir/'feature_candidates.json'):
        result = feature_rows.loc[(row['task'],row['model'])]
        if row['kind']=='mlp':
            row['params']={'hidden':[32,16]}
        registry.append(dict(point=18,cv_rmse=float(result.cv_rmse),eligible=bool(result.eligible),**row))
    assert len(registry)==51
    selected={}
    for task in ('modulus','strength','ratio'):
        subset = [r for r in registry if r['task']==task]
        eligible=[r for r in subset if r['eligible']]
        pool=eligible or [r for r in subset if r['kind'] in ('dummy_mean','dummy_median')]
        best=min(pool,key=lambda r:(r['cv_rmse'],r['point'],r['model'],r['seed']))
        selected[task]=dict(point=best['point'],model=best['model'],seed=best['seed'],
                            cv_rmse=best['cv_rmse'],meets_baseline_criterion=bool(eligible))
    locked = dict(policy=cfg['test_policy'], test_metrics_at_freeze=False,
                  selection='Лучший по средней CV RMSE среди моделей, прошедших критерий сравнения с базовым прогнозом. '
                            'Для новых признаков дополнительно минимум семь выигрышей над исходными входами. '
                            'При отсутствии кандидата выбирается лучший постоянный прогноз по CV.',
                  source_sha256={str(p.relative_to(root)):sha256(p) for p in inputs},
                  registry=registry,selected=selected)
    save_json(path, locked)
    (out/'freeze.sha256').write_text(sha256(path)+'\n')
    return locked


def evaluate(root, out, cfg):
    path=out/'freeze.json'
    locked=read_json(path)
    assert sha256(path)==(out/'freeze.sha256').read_text().strip()
    assert all(sha256(root/p)==h for p,h in locked['source_sha256'].items())
    destination=out/'24_evaluation'
    if (destination/'metrics.csv').exists():
        raise FileExistsError('Итоговые метрики уже зафиксированы в этой среде')
    destination.mkdir(exist_ok=True)
    base = read_json(root/'config/baselines.json')
    data, original, scales, _, folds, test_ids, _ = load_training_bundle(root,base)
    assert len(data)==655 and len(test_ids)==281 and not set(data.index)&set(test_ids)
    normalized=pd.read_csv(root/'artifacts/preprocessing/local/normalized.csv',
                           index_col='source_index',float_precision='round_trip').loc[test_ids]
    test=pd.read_csv(root/'artifacts/cleaning/local/cleaned.csv',
                     index_col='source_index',float_precision='round_trip').loc[test_ids]
    assert normalized.index.equals(test.index)
    model_cfg=read_json(root/'config/model_experiments.json')
    prior=root/'artifacts/model_experiments/local'
    oof={
        14:pd.read_csv(root/'artifacts/baselines/local/oof_predictions.csv',float_precision='round_trip'),
        15:pd.read_csv(prior/'oof_predictions.csv',float_precision='round_trip'),
        18:pd.read_csv(out/'18_features/oof_predictions.csv',float_precision='round_trip'),
    }
    oof[16]=oof[17]=oof[15]
    previous=pd.read_csv(root/'artifacts/reporting/Метрики_MSE_MAE_MAPE.csv',float_precision='round_trip')
    train_pos=np.arange(len(data))
    fit_pos=np.arange(len(data))
    test_pos=np.arange(len(data),len(data)+len(test))
    raw=pd.concat([original,test],axis=0)
    rows,predictions=[],[]
    for row in locked['registry']:
        task,model,seed,point = row['task'],row['model'],row['seed'],row['point']
        spec=base['tasks'][task]
        features,target=spec['features'],spec['target']
        X=np.vstack([data[features].to_numpy(),normalized[features].to_numpy()])
        y=data[target].to_numpy()
        X_train,X_test=augment(X,raw,features,row['group'],fit_pos,test_pos)
        if row['kind']=='mlp':
            estimator, epoch, _, train_fit, stop = fit_network(
                X_train,y,train_pos,row['params']['hidden'],seed,model_cfg['neural'])
            n_fit,n_early=len(train_fit),len(stop)
        else:
            if row['kind'] in ('dummy_mean','dummy_median'):
                estimator=DummyRegressor(strategy=row['kind'].split('_')[1])
            else:
                estimator=make_estimator(row['kind'],row['params'],seed)
            estimator.fit(X_train,y)
            epoch,n_fit,n_early=None,len(train_pos),0
        s=scales[spec['target_parameters']]
        factor,offset=s['scale'][0],s['offset'][0]
        column=f'{task}__{model}' + (f'__{seed}' if point in (15,16,17) else '')
        table=oof[point]
        np.testing.assert_array_equal(table.source_index,data.index)
        chosen=locked['selected'][task]
        is_selected=(point,model,seed)==(chosen['point'],chosen['model'],chosen['seed'])
        for scope,indices,truth,pred in [
            ('train',data.index,original[target].to_numpy(),(estimator.predict(X_train)-offset)/factor),
            ('oof',data.index,original[target].to_numpy(),table[column].to_numpy()),
            ('test',test.index,test[target].to_numpy(),(estimator.predict(X_test)-offset)/factor)]:
            assert np.isfinite(pred).all()
            result=metric_values(truth,pred,base['mape_zero_threshold'])
            mse=float(np.mean((pred-truth)**2))
            if point<=17 and scope in ('train','oof'):
                historical=previous[(previous.task==task)&(previous.model==model)&(previous.point==point)
                                    &(previous.scope==scope)&(previous.seed.isna()|previous.seed.eq(seed))]
                assert len(historical)==1
                np.testing.assert_allclose(result['rmse'],historical.rmse.iloc[0],rtol=1e-10,atol=1e-10)
            rows.append(dict(point=point,task=task,model=model,seed=seed,group=row['group'],
                             scope=scope,n=len(truth),unit=spec['unit'],mse=mse,
                             cv_rmse=row['cv_rmse'],selected_by_cv=is_selected,
                             n_fit=n_fit,n_early_stop=n_early,best_epoch=epoch,**result))
            if scope=='test' or is_selected:
                predictions.extend(dict(point=point,task=task,model=model,seed=seed,scope=scope,
                                        source_index=int(index),actual=float(y_),prediction=float(p),
                                        residual=float(y_-p),selected_by_cv=is_selected)
                                   for index,y_,p in zip(indices,truth,pred))
    metrics=pd.DataFrame(rows)
    predictions=pd.DataFrame(predictions)
    assert len(metrics)==153 and len(metrics[metrics.selected_by_cv])==9
    assert set(predictions.loc[predictions.scope=='test','source_index'])==set(test_ids)
    assert not set(predictions.loc[predictions.scope!='test','source_index'])&set(test_ids)
    for key,g in predictions.groupby(['point','task','model','seed','scope']):
        point,task,model,seed,scope=key
        reference=metrics[(metrics.point==point)&(metrics.task==task)&(metrics.model==model)
                          &(metrics.seed==seed)&(metrics.scope==scope)]
        assert len(reference)==1
        np.testing.assert_allclose(np.mean(g.residual**2),reference.mse.iloc[0],rtol=1e-12,atol=1e-12)
    metrics.to_csv(destination/'metrics.csv',index=False)
    predictions.to_csv(destination/'predictions.csv',index=False)
    metrics[metrics.selected_by_cv | metrics.model.isin(['dummy_mean','dummy_median'])].to_csv(
        destination/'selected_and_dummies.csv',index=False)
    save_json(destination/'evaluation_receipt.json',dict(freeze_sha256=sha256(path),train=655,test=281,
              configurations=len(locked['registry']),metric_rows=len(metrics),selected=locked['selected'],
              no_selection_on_test=True))
    return metrics
