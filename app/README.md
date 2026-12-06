# Приложение Streamlit: прогноз свойств композита

Приложение использует среднее по train для модуля упругости и ExtraTrees для прочности при растяжении. Контрольная форма выдает 73,24 ГПа и 2671,64 МПа. Ввод за границами train вызывает предупреждение.

Подготовьте две разрешенные учебные книги и выполните [маршрут 07](../README.md#локальный-прогон-07). Этап `25_bundle` вызывает `python -m app.build`, сверяет четыре метрики на 281 отложенной строке и сохраняет модель в `$RUN/main/app/composite_models.joblib`. Этап `25_streamlit` проверяет штатный ввод и предупреждение.

```bash
cd "$RUN/main"
PYTHONPATH="$PWD/packages" python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --global.developmentMode false
```

На тесте ExtraTrees уступил постоянному прогнозу прочности по RMSE. Охват обучающей выборки сам по себе не подтверждает физическую применимость к новому материалу.

[Форма на Render](https://vkr-composites-q6tz.onrender.com/)
