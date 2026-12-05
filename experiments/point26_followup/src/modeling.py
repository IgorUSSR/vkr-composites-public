import numpy as np
from src.formal_models import fit_network, make_estimator
from src.settings import MODEL_CONFIG

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

def regression_scores(y, pred):
    error = y - pred
    squared = np.square(error)
    usable = np.abs(y) > 1e-8
    return {
        'RMSE': float(np.sqrt(squared.mean())),
        'MSE': float(squared.mean()),
        'MAE': float(np.abs(error).mean()),
        'R2': float(1 - squared.sum() / np.square(y - y.mean()).sum()),
        'MAPE_pct': float(100 * np.abs(error[usable]/y[usable]).mean()) if usable.any() else np.nan,
        'MAPE_n': int(usable.sum()),
    }

def predict_fold(X, y, train, test, name, parameters, seed):
    if name == 'mean':
        return np.full(len(test), y[train].mean())
    if name == 'median':
        return np.full(len(test), np.median(y[train]))
    if name in MODEL_CONFIG['neural']['architectures']:
        settings = MODEL_CONFIG['neural']
        fit, _ = train_test_split(train, test_size=settings['validation_fraction'], random_state=seed)
        x_scaled = MinMaxScaler().fit(X[fit]).transform(X)
        ym = MinMaxScaler().fit(y[fit, None])
        y_scaled = ym.transform(y[:, None]).ravel()
        model, _, _, _, _ = fit_network(
            x_scaled, y_scaled, train, settings['architectures'][name], seed, settings,
        )
        return ym.inverse_transform(model.predict(x_scaled[test])[:, None]).ravel()
    family = name.removesuffix('_tuned')
    model = make_estimator(family, parameters, seed)
    if family in ('ridge', 'elasticnet', 'lasso'):
        xm = MinMaxScaler().fit(X[train])
        ym = MinMaxScaler().fit(y[train, None])
        model.fit(xm.transform(X[train]), ym.transform(y[train, None]).ravel())
        return ym.inverse_transform(model.predict(xm.transform(X[test]))[:, None]).ravel()
    model.fit(X[train], y[train])
    return model.predict(X[test])

