"""Контрольные таблицы с независимыми и зависимыми маргиналами."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.baselines import metric_values
from src.data_contract import BP_COLUMNS, NUP_COLUMNS, TARGETS
from src.dependence import paired_statistics
from src.generator import draw
from src.permutation import ridge_permutation, p_value
from src.physics_features import feature_values


def generate(fit, n, specs, rng, mechanism, correlation, known):
    if mechanism in ('gaussian_copula', 'known_dependency'):
        cov = correlation if mechanism == 'gaussian_copula' else known
        uniform = stats.norm.cdf(rng.standard_normal((n, len(specs))) @ np.linalg.cholesky(cov).T)
    else:
        uniform = rng.random((n, len(specs)))
    data = {}
    for j, col in enumerate(fit.columns):
        u = uniform[:, j]
        if mechanism == 'independent_empirical':
            data[col] = np.sort(fit[col].to_numpy())[(u * len(fit)).astype(int)]
        elif col == NUP_COLUMNS[0]:
            data[col] = (u > 1 - specs[col]['probability_90']) * 90
        else:
            data[col] = draw(specs[col], u)
    return pd.DataFrame(data)


def run(fit, check, specs, tasks, out, cfg):
    rank = stats.rankdata(fit.to_numpy(), axis=0)
    z = stats.norm.ppf((rank - .5) / len(fit))
    correlation = .95 * np.corrcoef(z.T) + .05 * np.eye(z.shape[1])
    known = np.eye(z.shape[1])
    indices = [fit.columns.get_loc(c) for c in [BP_COLUMNS[1], *TARGETS]]
    for i in indices:
        for j in indices:
            if i != j:
                known[i,j] = .75
    pd.DataFrame(correlation, index=fit.columns, columns=fit.columns).to_csv(out/'copula_correlation.csv')
    reference = paired_statistics(check.to_numpy(), cfg['dependence_bins'])[2]
    metrics, structure, marginal = [], [], []
    for repeat in range(cfg['control_repeats']):
        seed = cfg['seed'] + 1000 + repeat
        rng = np.random.default_rng(seed)
        folds = list(KFold(cfg['control_folds'], shuffle=True, random_state=seed).split(check))
        for mechanism in ['original_check','independent_parametric','independent_empirical',
                          'gaussian_copula','known_dependency']:
            data = check if mechanism == 'original_check' else generate(fit,len(check),specs,rng,mechanism,correlation,known)
            effect = paired_statistics(data.to_numpy(), cfg['dependence_bins'])[2]
            distances = []
            for col in data.columns:
                ks = stats.ks_2samp(check[col], data[col], method='asymp').statistic
                distances.append(ks)
                marginal.append(dict(repeat=repeat,seed=seed,mechanism=mechanism,column=col,ks=ks))
            structure.append(dict(repeat=repeat,seed=seed,mechanism=mechanism,n=len(data),
                                  mean_marginal_ks=np.mean(distances),max_marginal_ks=max(distances),
                                  spearman_rmse_vs_observed=np.sqrt(np.mean((effect[1]-reference[1])**2)),
                                  mean_rank_bin_mi=effect[2].mean(),max_rank_bin_mi=effect[2].max()))
            for j, (task,spec) in enumerate(tasks.items()):
                y = data[spec['target']].to_numpy()
                X = data[spec['features']].to_numpy()
                extras = feature_values(data,spec['features'],'combined').to_numpy()
                perm = ridge_permutation(X,y,cfg,seed+20+j,cfg['permutations_preview'],folds)
                for model,group in [('dummy_mean','base'),('ridge','base'),('ridge','combined'),
                                    ('extra_trees','base'),('extra_trees','combined')]:
                    x = X if group == 'base' else np.c_[X,extras]
                    pred = np.full(len(data),np.nan)
                    scores = []
                    for fit_idx,valid in folds:
                        if model == 'dummy_mean':
                            estimator = DummyRegressor(strategy='mean')
                        elif model == 'ridge':
                            estimator = make_pipeline(StandardScaler(),Ridge(alpha=1))
                        else:
                            estimator = ExtraTreesRegressor(n_estimators=cfg['control_trees'],
                                                           max_depth=5,min_samples_leaf=5,
                                                           random_state=seed,n_jobs=1)
                        pred[valid] = estimator.fit(x[fit_idx],y[fit_idx]).predict(x[valid])
                        scores.append(np.sqrt(np.mean((pred[valid]-y[valid])**2)))
                    score = metric_values(y,pred)
                    metrics.append(dict(repeat=repeat,seed=seed,mechanism=mechanism,n=len(data),
                                        task=task,model=model,features=group,cv_rmse=np.mean(scores),
                                        ridge_mse_gain_perm=perm[0],ridge_perm_p=p_value(perm),**score))
    results = pd.DataFrame(metrics)
    ref = results[results.model.eq('dummy_mean')][['repeat','mechanism','task','cv_rmse']]
    results = results.merge(ref.rename(columns={'cv_rmse':'dummy_cv_rmse'}),on=['repeat','mechanism','task'],validate='many_to_one')
    results['rmse_gain_vs_dummy'] = 1 - results.cv_rmse / results.dummy_cv_rmse
    paired = results[results.features.eq('base')][['repeat','mechanism','task','model','cv_rmse']]
    results = results.merge(paired.rename(columns={'cv_rmse':'base_feature_cv_rmse'}),
                            on=['repeat','mechanism','task','model'],validate='many_to_one')
    results['rmse_gain_from_features'] = 1 - results.cv_rmse/results.base_feature_cv_rmse
    positive = results[(results.mechanism=='known_dependency') & (results.model=='ridge') & (results.features=='base')]
    assert positive.ridge_mse_gain_perm.median() > .25
    results.to_csv(out/'control_predictions_summary.csv',index=False)
    pd.DataFrame(structure).to_csv(out/'control_structure.csv',index=False)
    pd.DataFrame(marginal).to_csv(out/'control_marginals.csv',index=False)
    summary = results.groupby(['mechanism','task','model','features']).agg(
        rmse_gain_median=('rmse_gain_vs_dummy','median'),rmse_gain_min=('rmse_gain_vs_dummy','min'),
        rmse_gain_max=('rmse_gain_vs_dummy','max'),feature_gain_median=('rmse_gain_from_features','median'),
        r2_median=('r2','median'),ridge_perm_p_median=('ridge_perm_p','median')).reset_index()
    summary.to_csv(out/'control_comparison.csv',index=False)
    return summary
