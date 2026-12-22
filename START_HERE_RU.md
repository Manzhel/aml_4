# Как открыть и запустить проект

Эта инструкция рассчитана на первый запуск. Команды вводятся в терминале **из корневой папки проекта**.

## 1. Распакуйте архив и откройте папку

1. Скачайте `credit-risk-monitoring-project.zip`.
2. Распакуйте его в удобное место, например в `Загрузки` или `Документы`.
3. Откройте папку `credit-risk-monitoring-project` в Visual Studio Code (File → Open Folder) или откройте терминал прямо в этой папке.
4. Убедитесь, что рядом видны `train_model.py`, `monitoring_control.py`, `evidently_fairness.py`, папки `data`, `models`, `reports`, `monitoring`.

Не открывайте отдельные `.py` файлы двойным щелчком: их нужно запускать командами из терминала.

## 2. Установите Python

Рекомендуется Python 3.12. Проверка:

```bash
python3 --version
```

Если Python не установлен, установите Python 3.12 с официального сайта: https://www.python.org/downloads/ . На Windows используйте WSL2 (Ubuntu), инструкция ниже.

## 3. Создайте окружение и установите библиотеки

### macOS или Linux

Откройте Terminal и перейдите в распакованную папку проекта. Например, если папка находится в Downloads:

```bash
cd ~/Downloads/credit-risk-monitoring-project
```

Создайте виртуальное окружение и активируйте его:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Установите зависимости:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Проверьте, что основные пакеты установились:

```bash
python -c "import pandas, catboost, evidently, pyarrow; print('Библиотеки установлены')"
```

Если проверка вывела `Библиотеки установлены`, переходите дальше.

## 4. Скачайте Prometheus отдельно

Prometheus не включён в ZIP: официальный дистрибутив содержит бинарные файлы под конкретную операционную систему и архитектуру.

1. Откройте https://prometheus.io/download/ .
2. Скачайте стабильную сборку Prometheus для вашей ОС и архитектуры.
3. Распакуйте архив.
4. В распакованной папке должны лежать два исполняемых файла: `prometheus` и `promtool` (в Windows — `.exe`, но запускать этот проект рекомендуется внутри WSL2).
5. Скопируйте полный путь к папке с этими файлами.

В **том же терминале**, где будет запускаться проект, укажите путь. Пример для macOS:

```bash
export PROMETHEUS_DIR="$HOME/Downloads/prometheus-3.x.y.darwin-arm64"
```

Пример для Linux:

```bash
export PROMETHEUS_DIR="$HOME/Downloads/prometheus-3.x.y.linux-amd64"
```

Замените путь на настоящий. Не копируйте примеры с `3.x.y` буквально.

Проверьте путь:

```bash
"$PROMETHEUS_DIR/prometheus" --version
"$PROMETHEUS_DIR/promtool" --version
```

Если система пишет `Permission denied` в Linux/macOS, перейдите в папку Prometheus и выполните:

```bash
chmod +x prometheus promtool
```

Переменную `PROMETHEUS_DIR` придётся задавать заново в каждом новом терминале, если вы не добавили её в настройки оболочки.

## 5. Сгенерируйте HTML-отчёты fairness через Evidently

В архиве уже есть отчёты Evidently по дрейфу данных и целевого класса. Дополнительные fairness-отчёты создаются новым скриптом `evidently_fairness.py`.

В активированном окружении и из корневой папки проекта выполните:

```bash
python evidently_fairness.py
```

Скрипт обработает четыре сценария: `reference`, `age_drift`, `class_balance_drift`, `combined_drift`.

После запуска проверьте, что в `reports/evidently` появились:

```text
fairness_reference.html
fairness_age_drift.html
fairness_class_balance_drift.html
fairness_combined_drift.html
```

Для главной демонстрации fairness откройте `fairness_class_balance_drift.html`. В нём должны быть показаны две пользовательские метрики Evidently и тесты с порогом 0.08. При сценарии `class_balance_drift` ожидается превышение порога для DPD и EOD.

Если нужно сгенерировать только один отчёт:

```bash
python evidently_fairness.py class_balance_drift
```

Порог 0.08 (8 процентных пунктов) выбран для учебного примера. Его можно изменить, например:

```bash
python evidently_fairness.py --threshold 0.10
```

## 6. Запустите мониторинг

Убедитесь, что виртуальное окружение активно и `PROMETHEUS_DIR` задан.

Запуск:

```bash
python monitoring_control.py start
```

Скрипт проверит конфигурацию Prometheus, запустит Python exporter на порту 8000 и Prometheus на порту 9090.

Проверьте состояние:

```bash
python monitoring_control.py status
```

Ожидается, что оба процесса работают, сценарий — `reference`, а F1 для класса `bad` около `0.581818`.

## 7. Что открыть в браузере

Скопируйте адреса в браузер. Используйте именно `127.0.0.1`:

| Что открыть | Адрес | Что показать |
|---|---|---|
| Статус Python-сервиса | http://127.0.0.1:8000/status | Активный сценарий, F1, Precision, Recall |
| Метрики экспортера | http://127.0.0.1:8000/metrics | Текстовая метрика `model_f1_score` |
| Главная страница Prometheus | http://127.0.0.1:9090 | Интерфейс Prometheus |
| Targets | http://127.0.0.1:9090/targets | Job `ml_model` должен быть `UP` |
| Graph | http://127.0.0.1:9090/graph | График `model_f1_score` |
| Alerts | http://127.0.0.1:9090/alerts | Состояние `LowModelF1` |

На странице Graph:

1. В поле Expression введите `model_f1_score`.
2. Нажмите Execute.
3. Перейдите на вкладку Graph.

На странице Targets найдите `ml_model`: состояние должно быть `UP`.

## 8. Откройте HTML-отчёты Evidently

Можно открыть HTML-файл двойным щелчком через проводник или перетащить его в браузер.

Расположение отчётов:

```text
reports/evidently/age_drift.html
reports/evidently/class_balance_drift.html
reports/evidently/combined_drift.html
reports/evidently/fairness_class_balance_drift.html
```

Что показывать:

- `age_drift.html` — изменение распределения признака `age`;
- `class_balance_drift.html` — изменение распределения `class` и выходов модели;
- `fairness_class_balance_drift.html` — DPD и EOD по группам `female` и `male` с тестами Evidently.

## 9. Продемонстрируйте реальный алерт

Сначала убедитесь, что активен сценарий `reference` и в Prometheus F1 около `0.581818`.

В новом окне терминала (или в текущем, если вкладка не занята) из корневой папки проекта выполните:

```bash
python switch_scenario.py age_drift
```

Exporter рассчитает метрики на сценарии `age_drift`. F1 снизится примерно до `0.567742`, то есть станет ниже порога `0.57`.

Откройте или обновите:

```text
http://127.0.0.1:9090/alerts
```

Правило должно пройти состояния:

1. `Inactive` — условие не выполняется.
2. `Pending` — F1 ниже 0.57, начался отсчёт 30 секунд.
3. `Firing` — условие сохранялось не менее 30 секунд.

С учётом интервала сбора и проверки правил обычно требуется около 35–45 секунд. Не переключайте сценарий до появления `Firing`.

Верните исходное состояние:

```bash
python switch_scenario.py reference
```

После следующего сбора метрики и проверки правила состояние вернётся в `Inactive`.

Другие сценарии:

```bash
python switch_scenario.py class_balance_drift
python switch_scenario.py combined_drift
```

## 10. Остановите проект

Когда закончите:

```bash
python monitoring_control.py stop
```

Это остановит exporter и Prometheus. Данные Prometheus сохраняются в `.runtime/prometheus`, пока вы не удалите эту папку.

## 11. Полностью пересчитать эксперимент

Это не нужно для обычной демонстрации: в архиве уже есть модель, данные и отчёты. Полный цикл нужен, если вы хотите заново получить исходные данные, обучить CatBoost и пересоздать сценарии.

```bash
python monitoring_control.py stop
python prepare_data.py
python train_model.py
python simulate_drift.py
python detect_drift.py
python assess_fairness.py
python evidently_fairness.py
```

`prepare_data.py` скачивает `credit-g` из OpenML, поэтому для полного пересчёта нужен интернет. Для запуска готовой модели и мониторинга интернет не требуется.

## 12. Windows

Для Windows используйте Ubuntu в WSL2:

1. Установите WSL2 и дистрибутив Ubuntu.
2. Распакуйте проект в файловую систему Ubuntu, например в `~/projects/credit-risk-monitoring-project`.
3. Откройте приложение Ubuntu.
4. Выполните те же Linux-команды из разделов 2–10.
5. Скачайте Linux-сборку Prometheus, не Windows `.exe`.

Не запускайте `monitoring_control.py` из обычного cmd или PowerShell: управление процессами и команды проверки ориентированы на Unix-подобную среду.

## 13. Частые ошибки

**`Не найден prometheus` или `Не найден promtool`.** Проверьте `PROMETHEUS_DIR` и убедитесь, что в указанной папке лежат оба файла. Путь задаётся в том же терминале, из которого запускается проект.

**Порт 8000 или 9090 занят.** Остановите старый экземпляр Prometheus или exporter. Не запускайте несколько копий проекта одновременно.

**`ml_model` показывает DOWN.** Откройте `http://127.0.0.1:8000/status`. Если он не открывается, exporter не запущен. Посмотрите журнал `.runtime/metrics_server.log`.

**График пустой.** Подождите 5–10 секунд после запуска, нажмите Execute ещё раз, убедитесь, что выбрано окно времени, включающее текущий запуск.

**Алерт не переходит в Firing.** Убедитесь, что сценарий — `age_drift`, F1 меньше 0.57, job `ml_model` имеет статус UP. Подождите около 45 секунд.

**Не запускается `evidently_fairness.py`.** Проверьте, что виртуальное окружение активировано и `evidently` установлен. При отсутствии Parquet-выходов сначала выполните `train_model.py` и `simulate_drift.py`.
