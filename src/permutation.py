"""Перестановка только цели и положительные контроли статистик."""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from src.dependence import block_shuffle, paired_statistics


def ridge_permutation(X, y, cfg, seed, budget, folds):
    rng = np.random.default_rng(seed)
    n = len(y)
    samples = np.column_stack([y] + [y[block_shuffle(n, cfg['permutation_block_rows'], rng)]
                                    for _ in range(budget)])
    sum_model, sum_dummy = np.zeros(samples.shape[1]), np.zeros(samples.shape[1])
    for fit, valid in folds:
        s = StandardScaler().fit(X[fit])
        a, b = s.transform(X[fit]), s.transform(X[valid])
        coefficients = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ samples[fit])
        base = samples[fit].mean(axis=0)
        sum_model += np.square(samples[valid] - (b @ coefficients + base)).sum(axis=0)
        sum_dummy += np.square(samples[valid] - base).sum(axis=0)
    return 1 - sum_model / sum_dummy


def p_value(values):
    return float((1 + np.sum(values[1:] >= values[0] - 1e-14)) / len(values))


def run(frame, tasks, out, cfg):
    data = frame[frame.index >= cfg['tail_start_index']]
    folds = list(KFold(5, shuffle=True, random_state=42).split(data))
    budget = cfg['permutations_final']
    results, nulls = [], []
    for j, (task, spec) in enumerate(tasks.items()):
        X, y = data[spec['features']].to_numpy(), data[spec['target']].to_numpy()
        scores = ridge_permutation(X, y, cfg, cfg['seed']+100+j, budget, folds)
        results.append(dict(task=task, n=len(data), ridge_mse_reduction=scores[0],
                            p_preview=p_value(scores[:1+cfg['permutations_preview']]),
                            p_final=p_value(scores), p_final_3targets=min(1, 3*p_value(scores))))
        nulls.extend(dict(task=task, replicate=b, mse_reduction=x) for b, x in enumerate(scores))
    rng = np.random.default_rng(cfg['seed'] + 202)
    X = rng.normal(size=(300, 3))
    y = 3 * X[:, 0] + rng.normal(scale=.25, size=len(X))
    splits = list(KFold(5, shuffle=True, random_state=42).split(X))
    score = ridge_permutation(X, y, cfg, cfg['seed']+203, cfg['permutations_preview'], splits)
    x = np.linspace(-1, 1, 300)
    y_quad = x*x
    obs = paired_statistics(np.c_[x, y_quad], cfg['dependence_bins'])[2]
    mi_null = [paired_statistics(np.c_[x, rng.permutation(y_quad)], cfg['dependence_bins'])[2][2, 0]
               for _ in range(cfg['permutations_preview'])]
    mi_p = p_value(np.r_[obs[2,0], mi_null])
    assert p_value(score) <= .01 and mi_p <= .01 and abs(obs[0,0]) < 1e-12
    pd.DataFrame([dict(test='known_linear', effect=score[0], p=p_value(score)),
                  dict(test='known_quadratic', effect=obs[2,0], p=mi_p)]).to_csv(out/'positive_controls.csv', index=False)
    pd.DataFrame(nulls).to_csv(out/'target_permutation_scores.csv', index=False)
    result = pd.DataFrame(results)
    result.to_csv(out/'target_permutation.csv', index=False)
    return result
