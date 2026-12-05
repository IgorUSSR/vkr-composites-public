"""Преобразования и прогнозы приложения в исходных единицах."""

import numpy as np
import pandas as pd

from src.preprocessing import apply_saved, encode_angle


def predict(bundle, raw):
    """Принимает таблицу входов, возвращает прогнозы и флаги диапазона train."""
    features = bundle["features"]
    if raw.columns.has_duplicates or set(raw.columns) != set(features) or raw.empty:
        raise ValueError("Требуется заполнить все входные параметры.")
    raw = raw.loc[:, features].astype(float)
    if not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Введите конечные числовые значения.")

    angle = bundle["angle"]
    scaled = pd.concat(
        [apply_saved(raw[scaler["columns"]], scaler) for scaler in bundle["input_scalers"]],
        axis=1,
    )
    scaled[angle["column"]] = encode_angle(raw[angle["column"]])
    inputs = scaled[features].to_numpy()
    result = pd.DataFrame(index=raw.index)
    for task, record in bundle["tasks"].items():
        target = record["spec"]["target"]
        estimate = pd.DataFrame({target: record["model"].predict(inputs)}, index=raw.index)
        result[task] = apply_saved(estimate, record["scaler"], inverse=True)[target]

    limits = bundle["train_limits"]
    # Угол проверен раньше как категория, а не как непрерывный диапазон.
    numeric = raw[list(limits["min"])]
    outside = numeric.lt(pd.Series(limits["min"])) | numeric.gt(pd.Series(limits["max"]))
    return result, outside
