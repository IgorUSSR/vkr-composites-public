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
