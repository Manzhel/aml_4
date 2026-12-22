ОТЧЁТЫ FAIRNESS ЧЕРЕЗ EVIDENTLY

Отчёты fairness_*.html и fairness_*.json создаются локально командой:

    python evidently_fairness.py

Скрипт добавляет в Evidently две пользовательские метрики:
- Demographic Parity Difference;
- Equal Opportunity Difference для благоприятного класса good.

Для обеих метрик применяется тест lte(0.08). Для сценария class_balance_drift
ожидается Fail, поскольку по таблице fairness_summary.csv разрывы составляют
примерно 0.090 и 0.119 соответственно.

CSV в reports/fairness — отдельный табличный расчёт Pandas; его не следует
называть HTML-отчётом Evidently.
