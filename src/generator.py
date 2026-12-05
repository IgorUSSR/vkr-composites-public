"""Конкурирующие модели маргинальных распределений и генерация контроля."""

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import log_ndtr, logsumexp, ndtr
from sklearn.model_selection import train_test_split

from src.data_contract import NUP_COLUMNS


FAMILIES = ('folded_normal', 'truncated_normal', 'clipped_normal', 'lognormal', 'gamma')


def fit_family(x, family):
    """Оценить параметры исходной нормали либо параметры гамма/логнормального закона."""
    x = np.asarray(x)
    if (x < 0).any() or (family != 'clipped_normal' and (x == 0).any()):
        return None
    scale = np.median(x) or x.std() or 1.0
    z = x / scale
    if family == 'lognormal':
        sigma, _, median = stats.lognorm.fit(z, floc=0)
        params = dict(sigma=float(sigma), median=float(median*scale))
    elif family == 'gamma':
        shape, _, theta = stats.gamma.fit(z, floc=0)
        params = dict(shape=float(shape), theta=float(theta*scale))
    else:
        positive = z > 0
        def loss(p):
            mu, log_sigma = p
            sigma = np.exp(log_sigma)
            log1 = stats.norm.logpdf(z[positive], mu, sigma)
            if family == 'folded_normal':
                log2 = stats.norm.logpdf(z[positive], -mu, sigma)
                log1 = logsumexp(np.stack([log1, log2]), axis=0)
            elif family == 'truncated_normal':
                log1 -= log_ndtr(mu / sigma)
            return -log1.sum() - (~positive).sum() * log_ndtr(-mu/sigma)
        initial_sigma = max(z.std(), .0001)
        bounds = [(0.0 if family == 'folded_normal' else -80.0, 80.0), (-14, 7)]
        starts = [[z.mean(), np.log(initial_sigma)], [0.0, np.log(max(initial_sigma, z.mean()))]]
        fits = [optimize.minimize(loss, p, bounds=bounds, method='L-BFGS-B') for p in starts]
        valid = [res for res in fits if res.success and np.isfinite(res.fun)]
        if not valid:
            return None
        best = min(valid, key=lambda res: res.fun)
        params = dict(mu=float(best.x[0]*scale), sigma=float(np.exp(best.x[1])*scale))
    return dict(family=family, **params)


def distribution(spec):
    family = spec['family']
    if family == 'folded_normal':
        return stats.foldnorm(spec['mu']/spec['sigma'], loc=0, scale=spec['sigma'])
    if family == 'truncated_normal':
        return stats.truncnorm(-spec['mu']/spec['sigma'], np.inf, loc=spec['mu'], scale=spec['sigma'])
    if family == 'clipped_normal':
        return stats.norm(loc=spec['mu'], scale=spec['sigma'])
    if family == 'gamma':
        return stats.gamma(spec['shape'], scale=spec['theta'])
    return stats.lognorm(spec['sigma'], scale=spec['median'])


def log_likelihood(x, spec):
    dist = distribution(spec)
    if spec['family'] != 'clipped_normal':
        return float(dist.logpdf(x).sum())
    return float(dist.logpdf(x[x > 0]).sum() + (x == 0).sum()*dist.logcdf(0))


def cdf(x, spec):
    p = distribution(spec).cdf(x)
    return np.where(x < 0, 0, p) if spec['family'] == 'clipped_normal' else p


def draw(spec, uniform):
    probability = np.clip(uniform, 1e-12, 1-1e-12)
    if spec['family'] == 'folded_normal':
        # Векторная бисекция CDF избегает отдельного скалярного поиска для каждого элемента.
        mu, sigma = spec['mu'], spec['sigma']
        lo = np.zeros_like(probability)
        hi = np.full_like(probability, mu + 9*sigma)
        for _ in range(52):
            mid = (lo + hi) / 2
            c = ndtr((mid-mu)/sigma) - ndtr((-mid-mu)/sigma)
            lo, hi = np.where(c < probability, mid, lo), np.where(c >= probability, mid, hi)
        return (lo + hi)/2
    x = distribution(spec).ppf(probability)
    return np.maximum(0, x) if spec['family'] == 'clipped_normal' else x


def ks_score(values, spec):
    x = np.sort(values)
    n = len(x)
    right = cdf(x, spec)
    left = cdf(np.nextafter(x, -np.inf), spec)
    return float(max(np.max(np.arange(1,n+1)/n-right), np.max(left-np.arange(n)/n)))


def run(frame, out, cfg):
    tail = frame[frame.index >= cfg['tail_start_index']]
    train_ids, check_ids = train_test_split(tail.index, test_size=cfg['generator_validation_fraction'],
                                           random_state=cfg['feature_seed'])
    fit, check = tail.loc[sorted(train_ids)], tail.loc[sorted(check_ids)]
    pd.DataFrame({'source_index':tail.index,
                  'role':np.where(tail.index.isin(train_ids),'fit','check')}).to_csv(out/'generator_split.csv', index=False)
    results, checks, bootstrap, quantiles = [], [], [], []
    rng = np.random.default_rng(cfg['seed'] + 22)
    best = {}
    for col in fit.columns:
        x, y = fit[col].to_numpy(), check[col].to_numpy()
        if col == NUP_COLUMNS[0]:
            assert fit[col].isin([0,90]).all()
            best[col] = {'family':'bernoulli_angle', 'probability_90':float(np.mean(x == 90))}
            checks.append(dict(column=col, family='bernoulli_angle',
                               validation_90_share=float(np.mean(y == 90)),
                               fitted_90_share=best[col]['probability_90']))
            continue
        candidates = []
        for family in FAMILIES:
            spec = fit_family(x, family)
            if spec is None:
                results.append(dict(column=col, family=family, fit_ok=False))
                continue
            ll, ll_check = log_likelihood(x,spec), log_likelihood(y,spec)
            aic = 4 - 2*ll
            results.append(dict(column=col, family=family, fit_ok=True, aic=aic,
                                mean_holdout_log_density=ll_check/len(y),
                                holdout_ks=ks_score(y, spec), **{k:v for k,v in spec.items() if k!='family'}))
            candidates.append((aic, spec))
        # Эмпирическое распределение имеет другую меру; AIC для него не используется.
        emp = stats.ks_2samp(x, y).statistic
        results.append(dict(column=col, family='empirical', fit_ok=True, holdout_ks=emp))
        aic, spec = min(candidates, key=lambda pair: pair[0])
        best[col] = spec
        observed = ks_score(y, spec)
        null = []
        for b in range(cfg['generator_bootstrap']):
            x_star = draw(spec, rng.random(len(x)))
            y_star = draw(spec, rng.random(len(y)))
            estimate = fit_family(x_star,spec['family'])
            if estimate is not None:
                stat = ks_score(y_star, estimate)
                null.append(stat)
                bootstrap.append(dict(column=col, replicate=b+1, ks_refit=stat))
        assert len(null) >= .95*cfg['generator_bootstrap']
        checks.append(dict(column=col, family=spec['family'], fit_aic=aic, holdout_ks=observed,
                           p_bootstrap=(1+sum(t>=observed for t in null))/(1+len(null)),
                           bootstrap_fits=len(null), empirical_holdout_ks=emp,
                           fitted_zero_mass=float(cdf(np.array([0]),spec)[0])))
        for q in (.01,.05,.10,.25,.5,.75,.90,.95,.99):
            quantiles.append(dict(column=col, q=q, observed=np.quantile(y,q),
                                  fitted=draw(spec,np.array([q]))[0]))
    pd.DataFrame(results).to_csv(out/'marginal_candidates.csv', index=False)
    pd.DataFrame(checks).to_csv(out/'generator_holdout.csv', index=False)
    pd.DataFrame(bootstrap).to_csv(out/'bootstrap_refits.csv', index=False)
    pd.DataFrame(quantiles).to_csv(out/'qq_quantiles.csv', index=False)
    return fit, check, best
