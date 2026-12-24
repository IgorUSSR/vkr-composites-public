"""Экспорт и локальная сверка утвержденных моделей итоговой оценки."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from app.predict import predict
from src.baselines import load_training_bundle, metric_values
from src.data_contract import sha256
from src.models import make_estimator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = ROOT / "app" / "composite_models.joblib"
TASKS = ("modulus", "strength")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def build(root, output):
    experiment = root / "artifacts/research_18_24/local"
    evaluation = experiment / "24_evaluation"
    freeze_path = experiment / "freeze.json"
    freeze_hash = sha256(freeze_path)
    freeze = read_json(freeze_path)
    receipt = read_json(evaluation / "evaluation_receipt.json")
    if (freeze_hash != (experiment / "freeze.sha256").read_text().strip()
            or freeze_hash != receipt["freeze_sha256"]
            or freeze["selected"] != receipt["selected"]):
        raise ValueError("Реестр моделей не соответствует итогам тестирования.")

    baselines_path = root / "config/baselines.json"
    if sha256(baselines_path) != freeze["source_sha256"]["config/baselines.json"]:
        raise ValueError("Изменилась конфигурация входов моделей.")
    config = read_json(baselines_path)
    train, raw_train, target_scalers, _, _, test_ids, _ = load_training_bundle(root, config)
    normalization = root / "artifacts/preprocessing/local"
    summary = read_json(normalization / "summary.json")
    transform = {}
    for name in ("candidate_inputs.json", "target_ratio.json", "angle_encoder.json"):
        relative = "parameters/" + name
        path = normalization / relative
        if sha256(path) != summary["artifact_sha256"][relative]:
            raise ValueError(f"Изменились параметры преобразования: {name}")
        transform[name] = read_json(path)

    features = config["tasks"][TASKS[0]]["features"]
    scalers = [transform[name] for name in ("candidate_inputs.json", "target_ratio.json")]
    numeric = [column for scaler in scalers for column in scaler["columns"]]
    angle = transform["angle_encoder.json"]
    if set(features) != set(numeric) | {angle["column"]} or angle["mapping"] != {"0": 0, "90": 1}:
        raise ValueError("Набор входов и преобразования несовместимы.")
    bundle = {
        "freeze_sha256": freeze_hash,
        "features": features,
        "angle": angle,
        "input_scalers": scalers,
        "example": raw_train.iloc[0][features].to_dict(),
        "train_limits": {
            "min": raw_train[numeric].min().to_dict(),
            "max": raw_train[numeric].max().to_dict(),
        },
        "tasks": {},
    }

    normalized = pd.read_csv(normalization / "normalized.csv", index_col="source_index",
                             float_precision="round_trip").loc[test_ids]
    raw_test = pd.read_csv(root / "artifacts/cleaning/local/cleaned.csv", index_col="source_index",
                           float_precision="round_trip").loc[test_ids]
    archived = pd.read_csv(evaluation / "metrics.csv")
    rows = []
    references = {}
    for task in TASKS:
        selection = freeze["selected"][task]
        key = ("point", "model", "seed")
        row, = (r for r in freeze["registry"]
                if r["task"] == task and all(r[k] == selection[k] for k in key))
        spec = config["tasks"][task]
        if row["group"] != "base" or spec["features"] != features:
            raise ValueError("Приложение рассчитано на утвержденные модели с общими базовыми входами.")

        kind = row["kind"]
        model = (DummyRegressor(strategy=kind.split("_", 1)[1])
                 if kind.startswith("dummy_") else make_estimator(kind, row["params"], row["seed"]))
        model.fit(train[features].to_numpy(), train[spec["target"]].to_numpy())
        scaler = target_scalers[spec["target_parameters"]]
        reference = (model.predict(normalized[features].to_numpy()) - scaler["offset"][0]) / scaler["scale"][0]
        references[task] = reference
        saved, = archived.loc[archived.task.eq(task) & archived.scope.eq("test")
                              & archived.selected_by_cv].to_dict("records")
        metrics = metric_values(raw_test[spec["target"]].to_numpy(), reference,
                                config["mape_zero_threshold"])
        for metric in ("rmse", "mae", "r2", "mape_percent"):
            np.testing.assert_allclose(metrics[metric], saved[metric], rtol=1e-10, atol=1e-10)
        mean, = archived.loc[archived.task.eq(task) & archived.scope.eq("test")
                             & archived.model.eq("dummy_mean")].rmse
        bundle["tasks"][task] = {
            "spec": spec, "model": model, "scaler": scaler, "name": row["model"],
            "test_rmse": metrics["rmse"], "mean_test_rmse": mean,
        }
        rows.append({"task": task, "model": row["model"], "test_rmse": metrics["rmse"]})

    output.parent.mkdir(parents=True, exist_ok=True)
    # Проверяем временный файл до замены ранее экспортированной модели.
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        joblib.dump(bundle, temporary, compress=3)
        restored = joblib.load(temporary)
        predictions, _ = predict(restored, raw_test[features])
        for row in rows:
            task = row["task"]
            np.testing.assert_allclose(predictions[task], references[task], rtol=1e-10, atol=1e-10)
            row["max_abs_difference"] = float(np.max(np.abs(predictions[task] - references[task])))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return {"test_rows": len(raw_test), "freeze_sha256": freeze_hash, "checks": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_BUNDLE)
    arguments = parser.parse_args()
    print(json.dumps(build(ROOT, arguments.output), ensure_ascii=False, indent=2))
