"""Парные эффекты и проверка общей гипотезы условной независимости."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def unit_center(a):
    a = a - a.mean(axis=0)
    norm = np.linalg.norm(a, axis=0)
    return a / np.where(norm > 0, norm, 1)


def rank_bins(a, bins):
    r = rankdata(a, axis=0, method='average')
    return np.minimum(((r - 1) * bins / len(a)).astype(int), bins - 1)


def mutual_information(q, i, j, bins):
    keys = q[:, i].T * bins + q[:, j].T + np.arange(len(i))[:, None] * bins**2
    hist = np.bincount(keys.ravel(), minlength=len(i) * bins**2).reshape(-1, bins, bins)
    p = hist / len(q)
    independent = p.sum(axis=1)[:, None, :] * p.sum(axis=2)[:, :, None]
    ratio = np.ones_like(p)
    np.divide(p, independent, out=ratio, where=p > 0)
    return (p * np.log(ratio)).sum(axis=(1, 2))


def block_shuffle(n, width, rng):
    return np.concatenate([rng.permutation(np.arange(start, min(start + width, n)))
                           for start in range(0, n, width)])


def paired_statistics(a, bins):
    i, j = np.asarray(list(combinations(range(a.shape[1]), 2))).T
    unit = unit_center(a)
    rank = unit_center(rankdata(a, axis=0))
    q = rank_bins(a, bins)
    return i, j, np.stack([(unit.T @ unit)[i, j], (rank.T @ rank)[i, j],
                            mutual_information(q, i, j, bins)])


def run(frame, out, cfg):
    names = ['pearson', 'spearman', 'rank_bin_mi']
    rows, maxima, globals_ = [], [], []
    B = cfg['permutations_final']
    B0 = cfg['permutations_preview']
    for group, data in [('full', frame), ('tail_ge_40', frame[frame.index >= cfg['tail_start_index']])]:
        a = data.to_numpy()
        k = cfg['dependence_bins']
        i, j, effect = paired_statistics(a, k)
        obs = abs(effect)
        unit, rank, q = unit_center(a), unit_center(rankdata(a, axis=0)), rank_bins(a, k)
        count = np.ones_like(obs)
        null_max = []
        rng = np.random.default_rng(cfg['seed'] + (20 if group == 'full' else 21))
        cols = np.arange(a.shape[1])
        for b in range(B):
            perm = np.column_stack([block_shuffle(len(a), cfg['permutation_block_rows'], rng) for _ in cols])
            u, r, h = unit[perm, cols], rank[perm, cols], q[perm, cols]
            null = np.stack([abs((u.T @ u)[i, j]), abs((r.T @ r)[i, j]), mutual_information(h, i, j, k)])
            count += null >= obs - 1e-14
            null_max.append(null.max(axis=1))
            if b == B0 - 1:
                preview = count.copy() / (B0 + 1)
        null_max = np.asarray(null_max)
        for m, metric in enumerate(names):
            maximum_p = (1 + (null_max[:, m, None] >= obs[m][None, :] - 1e-14).sum(axis=0)) / (B + 1)
            global_p = (1 + (null_max[:, m] >= obs[m].max() - 1e-14).sum()) / (B + 1)
            globals_.append(dict(group=group, n=len(data), metric=metric, max_effect=obs[m].max(),
                                 p_global=global_p, p_global_6families=min(1, 6*global_p)))
            maxima.extend(dict(group=group, metric=metric, replicate=b+1, value=x)
                          for b, x in enumerate(null_max[:, m]))
            for t, (x, y) in enumerate(zip(i, j)):
                rows.append(dict(group=group, n=len(data), x=data.columns[x], y=data.columns[y],
                                 metric=metric, effect=effect[m,t], p_preview=preview[m,t],
                                 p=count[m,t]/(B+1), p_max_complete_null=maximum_p[t],
                                 p_max_6families=min(1, 6*maximum_p[t])))
    pd.DataFrame(rows).to_csv(out/'pair_effects.csv', index=False)
    pd.DataFrame(maxima).to_csv(out/'pair_permutation_maxima.csv', index=False)
    table = pd.DataFrame(globals_)
    table.to_csv(out/'global_dependence.csv', index=False)
    return table
