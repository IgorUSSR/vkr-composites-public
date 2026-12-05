"""Поиск изменений структуры в порядке исходных индексов."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def scan(z, cuts):
    """Максимум стандартизованного разрыва средних по координатам."""
    n = len(z)
    sums = np.cumsum(z, axis=0)
    prefix = sums[cuts - 1]
    delta = prefix / cuts[:, None] - (sums[-1] - prefix) / (n - cuts[:, None])
    return np.max(np.abs(delta) * np.sqrt(cuts * (n - cuts) / n)[:, None], axis=1)


def run(frame, out, cfg):
    values = frame.to_numpy()
    ranks = rankdata(values, axis=0) / (len(frame) + 1)
    z = np.column_stack([ranks, (ranks - 0.5)**2, np.isclose(values, np.round(values), rtol=0, atol=1e-9)])
    sd = z.std(axis=0)
    z = (z - z.mean(axis=0))[:, sd > 0] / sd[sd > 0]
    cuts = np.arange(cfg['structure_min_prefix'], len(frame) - cfg['structure_min_suffix'] + 1)
    stat = scan(z, cuts)
    rng = np.random.default_rng(cfg['seed'] + 19)
    null = np.array([scan(z[rng.permutation(len(z))], cuts).max() for _ in range(cfg['permutations_final'])])
    index = frame.index.to_numpy()
    result = pd.DataFrame(dict(cut_position=cuts, right_first_id=index[cuts], score=stat))
    result['p_global_max'] = (1 + (null[:, None] >= stat[None, :]).sum(axis=0)) / (len(null) + 1)
    result.to_csv(out / 'scan.csv', index=False)
    pd.DataFrame({'scan_max_under_row_shuffle': null}).to_csv(out / 'scan_null.csv', index=False)
    best = int(result.loc[result.score.idxmax(), 'right_first_id'])
    rows, pairs = [], []
    for cut in sorted(set(cfg['historical_cuts'] + [best])):
        left, right = frame.loc[index < cut], frame.loc[index >= cut]
        for c in frame:
            for role, segment in [('prefix', left), ('suffix', right)]:
                x = segment[c]
                decimals = {f'rounded_{p}_share': np.isclose(x, x.round(p), rtol=0, atol=1e-9).mean()
                            for p in (0, 1, 2, 4, 6)}
                rows.append(dict(cut=cut, segment=role, column=c, n=len(x), n_unique=x.nunique(),
                                 zero_share=x.eq(0).mean(), median=x.median(), mean=x.mean(), sd=x.std(),
                                 q05=x.quantile(.05), q95=x.quantile(.95), lag1=x.autocorr(),
                                 **decimals))
            if left[c].median() and right[c].median():
                pairs.append(dict(cut=cut, column=c, median_ratio_suffix_prefix=right[c].median()/left[c].median()))
    pd.DataFrame(rows).to_csv(out / 'segments.csv', index=False)
    pd.DataFrame(pairs).to_csv(out / 'scale_ratios.csv', index=False)
    pd.DataFrame([dict(n=len(frame), exact_duplicates=int(frame.duplicated().sum()),
                       duplicate_rounded_2=int(frame.round(2).duplicated().sum()),
                       source_index_contiguous=bool(np.all(np.diff(index)==1)))]).to_csv(out/'repetitions.csv', index=False)
    return result.loc[result.score.idxmax()].to_dict()
