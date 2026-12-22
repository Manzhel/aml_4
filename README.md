# Credit Risk ML Monitoring

Учебный проект мониторинга модели CatBoost для бинарной классификации. В комплекте подготовленные данные, модель, сценарии контролируемого дрейфа, отчёты Evidently, расчёт fairness, Prometheus exporter и правило алерта.

## Что реализовано

- **CatBoost**: обученная модель `models/credit_risk.cbm`.
- **Data / target drift**: сравнение reference с `age_drift`, `class_balance_drift`, `combined_drift` через `DataDriftPreset` и `ValueDrift` Evidently.
- **Fairness**: разница благоприятного отбора (Demographic Parity Difference) и разница TPR благоприятного класса (Equal Opportunity Difference) между `female` и `male`.
- **Evidently fairness checks**: `evidently_fairness.py` реализует две пользовательские метрики Evidently и тесты `lte(0.08)`, которые дают Pass/Fail.
- **Prometheus**: `metrics_server.py` предоставляет `/metrics` и `/status`; метрики F1, precision, recall и accuracy.
- **Alerting**: правило `LowModelF1`, если `model_f1_score < 0.57` не менее 30 секунд.

## Быстрый запуск

Подробная инструкция: [START_HERE_RU.md](START_HERE_RU.md).

В macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PROMETHEUS_DIR="/полный/путь/к/папке/prometheus"
python evidently_fairness.py
python monitoring_control.py start
```

Далее откройте `http://127.0.0.1:9090/targets` и убедитесь, что `ml_model` имеет статус `UP`.

## Быстрые команды

```bash
python monitoring_control.py status
python switch_scenario.py age_drift
python switch_scenario.py class_balance_drift
python switch_scenario.py combined_drift
python switch_scenario.py reference
python monitoring_control.py stop
```

## Важные замечания по интерпретации

- В этом учебном проекте `bad` используется как положительный класс для F1, а `good` — как благоприятное решение для fairness.
- `sex` используется только для аудита групп и не включается напрямую в `feature_columns`. Однако исходный `personal_status` сохраняет информацию, связанную с полом; исключение колонки `sex` само по себе не исключает прокси-признаки.
- DPD и EOD — описательные показатели межгрупповых различий. Различие не доказывает причинную или намеренную дискриминацию.
- Порог `0.08` выбран для наглядной демонстрации и не является универсальным правовым или отраслевым стандартом.
- F1 рассчитывается на размеченных учебных выборках. В реальной эксплуатации метрики с истинными метками доступны только после получения фактических исходов.

## Дерево проекта

```text
credit-risk-monitoring-project/
├── data/                       # Данные и сценарии
├── models/                     # Обученная CatBoost-модель
├── reports/                    # Отчёты и результаты экспериментов
├── monitoring/                 # Prometheus config и alert rules
├── prepare_data.py             # Загрузка и подготовка
├── train_model.py              # Обучение CatBoost
├── simulate_drift.py           # Сценарии дрейфа
├── detect_drift.py             # Evidently Data/Target Drift
├── assess_fairness.py          # Числовые fairness-таблицы
├── evidently_fairness.py       # Fairness-метрики и тесты Evidently
├── metrics_server.py           # Prometheus exporter
├── monitoring_control.py       # Запуск/остановка сервисов
├── switch_scenario.py          # Смена сценария
└── START_HERE_RU.md            # Подробная инструкция
```

## Требования

Рекомендуется Python 3.11/3.12. Prometheus скачивается отдельно с https://prometheus.io/download/ . Управление сервисами рассчитано на macOS и Linux; на Windows рекомендуется WSL2 Ubuntu.
