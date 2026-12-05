"""Фиксированные семейства регрессоров для пунктов 15 и 16."""

from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR


def make_estimator(name, settings, seed):
    factories = {
        'ridge': Ridge,
        'lasso': Lasso,
        'elasticnet': ElasticNet,
        'knn': KNeighborsRegressor,
        'svr': SVR,
        'random_forest': RandomForestRegressor,
        'extra_trees': ExtraTreesRegressor,
        'catboost': CatBoostRegressor,
    }
    options = dict(settings)
    if name in ('random_forest', 'extra_trees'):
        options.update(random_state=seed, n_jobs=1)
    if name == 'catboost':
        options.update(random_seed=seed, thread_count=1, loss_function='RMSE',
                       allow_writing_files=False, verbose=False)
    return factories[name](**options)

"""Один шаг обучения MLP и ранняя остановка по внутренней проверке."""

from copy import deepcopy

from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor


def fit_network(X, y, available, hidden, seed, settings):
    fit, stop = train_test_split(
        available, test_size=settings['validation_fraction'], random_state=seed,
    )
    model = MLPRegressor(
        hidden_layer_sizes=tuple(hidden), activation=settings['activation'],
        solver=settings['optimizer'], learning_rate_init=settings['learning_rate'],
        alpha=settings['alpha'], batch_size=settings['batch_size'],
        loss=settings['loss'], random_state=seed,
        early_stopping=False, max_iter=1,
    )
    best, significant_loss, patience = float('inf'), float('inf'), 0
    history = []
    for epoch in range(1, settings['max_epochs'] + 1):
        model.partial_fit(X[fit], y[fit])
        fit_loss = mean_squared_error(y[fit], model.predict(X[fit]))
        stop_loss = mean_squared_error(y[stop], model.predict(X[stop]))
        history.append({'epoch': epoch, 'fit_mse': fit_loss, 'stop_mse': stop_loss})
        if stop_loss < best:
            best, best_epoch, best_model = stop_loss, epoch, deepcopy(model)
        if significant_loss - stop_loss > settings['min_delta']:
            significant_loss, patience = stop_loss, 0
        else:
            patience += 1
        if patience >= settings['patience']:
            break
    return best_model, best_epoch, history, fit, stop
