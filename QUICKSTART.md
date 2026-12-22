# Краткий старт

Полная инструкция на русском: [START_HERE_RU.md](START_HERE_RU.md).

1. Установить Python 3.11/3.12.
2. Распаковать проект и открыть Terminal в корне папки.
3. Создать окружение и поставить пакеты:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

4. Скачать Prometheus с https://prometheus.io/download/ и задать путь:

```bash
export PROMETHEUS_DIR="/абсолютный/путь/к/распакованной/папке/prometheus"
```

5. Создать Evidently fairness-отчёты:

```bash
python evidently_fairness.py
```

6. Запустить exporter и Prometheus:

```bash
python monitoring_control.py start
```

7. Проверить `http://127.0.0.1:9090/targets`, затем Graph → `model_f1_score`.
8. Переключить сценарий для алерта:

```bash
python switch_scenario.py age_drift
```

9. Через примерно 35–45 секунд открыть `http://127.0.0.1:9090/alerts` и показать `Firing`.
10. Вернуть reference и остановить сервисы:

```bash
python switch_scenario.py reference
python monitoring_control.py stop
```

Важно: бинарники Prometheus не включены в проект; Windows поддерживается через WSL2 Ubuntu.
