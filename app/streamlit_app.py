"""Локальное приложение для двух учебных прогнозов по композитам."""

from pathlib import Path
import sys

# Streamlit запускает файл напрямую; пакет src расположен на уровне репозитория.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
import streamlit as st

from app.predict import predict

BUNDLE_PATH = Path(__file__).with_name("composite_models.joblib")
LABELS = {
    "Плотность, кг/м3": "Плотность, кг/м³",
    "модуль упругости, ГПа": "Исходный модуль упругости, ГПа",
    "Количество отвердителя, м.%": "Количество отвердителя, масс. %",
    "Содержание эпоксидных групп,%_2": "Содержание эпоксидных групп, %",
    "Температура вспышки, С_2": "Температура вспышки, °C",
    "Поверхностная плотность, г/м2": "Поверхностная плотность, г/м²",
    "Потребление смолы, г/м2": "Потребление смолы, г/м²",
    "Угол нашивки, град": "Угол нашивки, °",
}
MODEL_LABELS = {"dummy_mean": "Среднее на обучающей выборке", "extra_trees": "ExtraTrees"}

st.set_page_config(page_title="Прогноз свойств композита", layout="centered")
st.title("Прогноз свойств композита")

if not BUNDLE_PATH.is_file():
    st.error("Подготовьте модели командой `python -m app.build` из корня репозитория.")
    st.stop()

try:
    bundle = joblib.load(BUNDLE_PATH)
except (OSError, ValueError, EOFError) as error:
    st.error(f"Не удалось прочитать модели. Выполните `python -m app.build` повторно. {error}")
    st.stop()

st.caption("Начальные значения взяты из одной строки обучающей выборки.")
st.caption("Для шага, плотности нашивки и отношения используйте шкалы исходного датасета.")
with st.form("composite_parameters"):
    values = {}
    columns = st.columns(2)
    for i, feature in enumerate(bundle["features"]):
        label = LABELS.get(feature, feature)
        default = bundle["example"][feature]
        with columns[i % len(columns)]:
            if feature == bundle["angle"]["column"]:
                angles = [int(value) for value in bundle["angle"]["mapping"]]
                values[feature] = st.selectbox(label, angles, index=angles.index(int(default)))
            else:
                values[feature] = st.number_input(label, value=float(default), format="%.8f")
    submitted = st.form_submit_button("Рассчитать", type="primary")

if submitted:
    try:
        predictions, outside = predict(bundle, pd.DataFrame([values]))
    except (TypeError, ValueError) as error:
        st.error(str(error))
        st.stop()
    flags = [LABELS.get(name, name) for name, marked in outside.iloc[0].items() if marked]
    if flags:
        st.warning("За диапазоном обучающей выборки: " + ", ".join(flags) + ".")
    for slot, (task, record) in zip(st.columns(2), bundle["tasks"].items()):
        with slot:
            st.metric(record["spec"]["target"], f"{predictions.at[0, task]:.2f}")
            st.caption(MODEL_LABELS[record["name"]])
            st.caption(f"RMSE на test: {record['test_rmse']:.2f} {record['spec']['unit']}")
    strength = bundle["tasks"]["strength"]
    if strength["test_rmse"] >= strength["mean_test_rmse"]:
        st.info("На отложенной выборке прогноз прочности ExtraTrees уступил прогнозу средним.")

st.caption("Учебная оценка по исходному датасету. Для новых материалов нужна проверка испытаниями.")
