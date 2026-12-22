"""Проверить живой мониторинг, записать смену сценариев и график F1.

Запуск: .venv/bin/python verify_monitoring.py
Нужно около минуты. В конце восстанавливается первоначальный сценарий.
"""

import json
import math
import time
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from prometheus_client.parser import text_string_to_metric_families


ROOT = Path(__file__).resolve().parent
SERVICE = "http://127.0.0.1:8000"
PROMETHEUS = "http://127.0.0.1:9090"
QUERY = 'model_f1_score{job="ml_model"}'
OUTPUT_DIR = ROOT / "reports/monitoring"


def get_json(url):
    with urlopen(url, timeout=5) as response:
        return json.load(response)


def select(scenario):
    request = Request(f"{SERVICE}/scenario", data=json.dumps({"scenario": scenario}).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=15) as response:
        return json.load(response)


def prom_query(expression):
    response = get_json(f"{PROMETHEUS}/api/v1/query?{urlencode({'query': expression})}")
    if response["status"] != "success":
        raise RuntimeError(f"Ошибка запроса Prometheus: {response}")
    return response["data"]["result"]


def wait_for_value(expected, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        values = prom_query(QUERY)
        up = prom_query('up{job="ml_model"}')
        if (len(values) == 1 and len(up) == 1 and float(up[0]["value"][1]) == 1
                and math.isclose(float(values[0]["value"][1]), expected, abs_tol=1e-14, rel_tol=0)):
            return values[0]
        time.sleep(0.5)
    raise RuntimeError(f"Prometheus не собрал F1={expected}")


def main():
    expected = json.loads((ROOT / "reports/scenario_metrics.json").read_text())
    original = get_json(f"{SERVICE}/status")["scenario"]
    start = time.time()
    events = []
    try:
        # Невалидный сценарий не должен менять текущее состояние и метрики.
        before = get_json(f"{SERVICE}/status")
        try:
            select("unknown_scenario")
        except HTTPError as error:
            if error.code != 400:
                raise
        else:
            raise RuntimeError("Неизвестный сценарий не был отклонён")
        if get_json(f"{SERVICE}/status") != before:
            raise RuntimeError("Невалидный запрос изменил состояние")

        for scenario in ["reference", "age_drift", "class_balance_drift", "combined_drift", "reference"]:
            status = select(scenario)
            target_f1 = expected[scenario]["f1"]
            if not math.isclose(status["f1"], target_f1, abs_tol=1e-14, rel_tol=0):
                raise RuntimeError(f"F1 сервиса не совпал с этапом 3: {scenario}")
            with urlopen(f"{SERVICE}/metrics", timeout=5) as response:
                exposed = response.read().decode()
            samples = [sample for family in text_string_to_metric_families(exposed) for sample in family.samples]
            f1 = [sample for sample in samples if sample.name == "model_f1_score"]
            if len(f1) != 1 or f1[0].labels or f1[0].value != status["f1"]:
                raise RuntimeError("F1 должен публиковаться одной метрикой без метки scenario")
            active = [sample for sample in samples if sample.name == "model_active_scenario" and sample.value == 1]
            if len(active) != 1 or active[0].labels["scenario"] != scenario:
                raise RuntimeError("Неверно опубликован активный сценарий")
            scraped = wait_for_value(target_f1)
            events.append({"scenario": scenario, "changed_at": status["evaluated_at_unix_seconds"],
                           "expected_f1": target_f1, "prometheus_value": float(scraped["value"][1])})
            print(f"{scenario}: F1={target_f1:.6f}; /metrics совпадает; Prometheus up=1 — OK", flush=True)
            # Дополнительное время даёт минимум ещё один сбор и видимый участок графика.
            time.sleep(6)
    finally:
        select(original)
    end = time.time()
    response = get_json(f"{PROMETHEUS}/api/v1/query_range?{urlencode({'query': QUERY, 'start': start, 'end': end, 'step': 1})}")
    if response["status"] != "success" or len(response["data"]["result"]) != 1:
        raise RuntimeError("Ожидался один временной ряд model_f1_score")
    series = response["data"]["result"][0]
    observed = [float(value) for _, value in series["values"]]
    for metric in expected.values():
        if not any(math.isclose(value, metric["f1"], abs_tol=1e-14, rel_tol=0) for value in observed):
            raise RuntimeError("В истории Prometheus отсутствует один из сценариев")
    targets = get_json(f"{PROMETHEUS}/api/v1/targets")["data"]["activeTargets"]
    ml_targets = [target for target in targets if target["labels"].get("job") == "ml_model"]
    if len(ml_targets) != 1 or ml_targets[0]["health"] != "up" or ml_targets[0]["lastError"]:
        raise RuntimeError("Цель ml_model не в состоянии UP")
    OUTPUT_DIR.mkdir(exist_ok=True)
    zone = ZoneInfo("Asia/Yekaterinburg")
    data = pd.DataFrame([
        {"timestamp": timestamp, "local_time": datetime.fromtimestamp(timestamp, zone).isoformat(), "model_f1_score": float(value)}
        for timestamp, value in series["values"]
    ])
    data.to_csv(OUTPUT_DIR / "f1_timeseries.csv", index=False)
    (OUTPUT_DIR / "verification.json").write_text(json.dumps({
        "query": QUERY, "query_range_step_seconds": 1,
        "start_unix_seconds": start, "end_unix_seconds": end,
        "events": events, "restored_scenario": original,
        "active_targets": targets, "series": series,
        "checks": {"scenario_validation": True, "real_f1_matches_stage_3": True,
                   "metrics_format": True, "one_active_scenario": True,
                   "target_up": True, "all_scenario_values_in_prometheus_history": True},
    }, ensure_ascii=False, indent=2) + "\n")
    fig, axis = plt.subplots(figsize=(12, 4.5))
    times = [datetime.fromtimestamp(timestamp, zone) for timestamp, _ in series["values"]]
    axis.step(times, observed, where="post", linewidth=2, label="model_f1_score")
    axis.axhline(expected["reference"]["f1"], color="gray", linestyle="--", alpha=0.6, label="Исходный F1")
    for index, event in enumerate(events):
        changed = datetime.fromtimestamp(event["changed_at"], zone)
        axis.axvline(changed, color="gray", alpha=0.25)
        axis.text(changed, 0.99 if index % 2 == 0 else 0.88, event["scenario"],
                  transform=axis.get_xaxis_transform(), fontsize=8, va="top")
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=zone))
    axis.set(title="F1 из истории Prometheus при смене сценариев", ylabel="F1 для bad",
             xlabel="Время (Asia/Yekaterinburg)")
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "f1_history.png", dpi=160)
    plt.close(fig)
    print(f"Проверка и график сохранены: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
