"""Проверить LowModelF1: inactive → pending → firing → inactive.

Запуск: .venv/bin/python verify_alert.py
Использует реальный age_drift; после проверки возвращает reference.
Скриншот делается отдельным headless Chrome с профилем внутри .runtime/.
"""

import hashlib
import json
import math
import subprocess
import shutil
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "reports/alerts"
PROMETHEUS = "http://127.0.0.1:9090"
SERVICE = "http://127.0.0.1:8000"
ALERT_NAME = "LowModelF1"


def get_json(url):
    with urlopen(url, timeout=5) as response:
        return json.load(response)


def api(path):
    result = get_json(f"{PROMETHEUS}/api/v1/{path}")
    if result["status"] != "success":
        raise RuntimeError(f"Ошибка API: {result}")
    return result["data"]


def select(scenario):
    request = Request(f"{SERVICE}/scenario", data=json.dumps({"scenario": scenario}).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=15) as response:
        return json.load(response)


def get_rule():
    rules = [rule for group in api("rules?type=alert")["groups"] for rule in group["rules"]
             if rule["name"] == ALERT_NAME]
    if len(rules) != 1 or rules[0]["health"] not in ("ok", "unknown"):
        raise RuntimeError(f"Ожидалось одно исправное правило {ALERT_NAME}: {rules}")
    return rules[0]


def write_json(name, data):
    (OUTPUT_DIR / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    with urlopen(Request(f"{PROMETHEUS}/-/reload", data=b"", method="POST"), timeout=10):
        pass
    rule = get_rule()
    if rule["duration"] != 30 or rule["query"] != 'model_f1_score{job="ml_model"} < 0.57':
        raise RuntimeError(f"Загружено неожиданное правило: {rule}")
    events = []

    def wait_state(state, timeout=65, expected_f1=None):
        deadline = time.monotonic() + timeout
        last_state = None
        while time.monotonic() < deadline:
            current = get_rule()
            if current["state"] != last_state:
                print(f"Состояние {ALERT_NAME}: {current['state']}", flush=True)
                events.append({"observed_at_unix_seconds": time.time(), "state": current["state"]})
                last_state = current["state"]
            values = api("query?" + urlencode({"query": 'model_f1_score{job="ml_model"}'}))["result"]
            f1_matches = (len(values) == 1 and (expected_f1 is None or math.isclose(
                float(values[0]["value"][1]), expected_f1, abs_tol=1e-14, rel_tol=0)))
            if current["state"] == state and current["health"] == "ok" and f1_matches:
                return current
            time.sleep(0.5)
        raise RuntimeError(f"Не дождались состояния {state}")

    screenshot = OUTPUT_DIR / "low_f1_firing.png"
    reference = json.loads((ROOT / "reports/baseline_metrics.json").read_text())
    try:
        reference = select("reference")
        if reference["f1"] <= 0.57:
            raise RuntimeError("Исходный F1 должен быть выше порога")
        before = wait_state("inactive", timeout=20, expected_f1=reference["f1"])
        write_json("inactive_before.json", before)
        drift = select("age_drift")
        if drift["f1"] >= 0.57:
            raise RuntimeError("F1 возрастного сценария не пересёк порог")
        pending = wait_state("pending", timeout=20, expected_f1=drift["f1"])
        write_json("pending.json", pending)
        firing = wait_state("firing", expected_f1=drift["f1"])
        alerts = api("alerts")
        active = [alert for alert in alerts["alerts"]
                  if alert["labels"].get("alertname") == ALERT_NAME and alert["state"] == "firing"]
        if len(active) != 1 or not math.isclose(float(active[0]["value"]), drift["f1"], abs_tol=1e-14, rel_tol=0):
            raise RuntimeError(f"Не подтверждён firing с реальным F1: {active}")
        active_at = datetime.fromisoformat(active[0]["activeAt"].replace("Z", "+00:00")).timestamp()
        if time.time() - active_at < 30:
            raise RuntimeError("Алерт сработал раньше выдержки 30 секунд")
        write_json("firing_rule.json", firing)
        write_json("firing_alerts.json", alerts)

        chrome_candidates = [
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        ]
        chrome_path = next((candidate for candidate in chrome_candidates if candidate.exists()), None)
        chrome_on_path = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
        chrome = str(chrome_path) if chrome_path else chrome_on_path
        if chrome:
            capture = subprocess.run([
                chrome, "--headless=new", "--disable-gpu", "--no-first-run",
                "--no-default-browser-check", "--disable-background-networking",
                f"--user-data-dir={ROOT / '.runtime/chrome-alert'}",
                "--window-size=1600,420", "--hide-scrollbars", "--virtual-time-budget=5000",
                f"--screenshot={screenshot}", f"{PROMETHEUS}/alerts",
            ], capture_output=True, text=True, timeout=30)
            (ROOT / ".runtime/chrome-alert.log").write_text(capture.stdout + capture.stderr)
            if capture.returncode != 0 or not screenshot.exists() or screenshot.stat().st_size < 5000:
                raise RuntimeError("Не удалось получить скриншот; журнал .runtime/chrome-alert.log")
            print(f"Скриншот активного алерта: {screenshot}", flush=True)
        else:
            print("Chrome/Chromium не найден: состояние Firing подтверждено через Prometheus API; скриншот не создан.", flush=True)
    finally:
        select("reference")
        resolved = wait_state("inactive", timeout=25, expected_f1=reference["f1"])
        write_json("inactive_after.json", resolved)

    up = api("query?" + urlencode({"query": 'up{job="ml_model"}'}))["result"]
    if len(up) != 1 or float(up[0]["value"][1]) != 1:
        raise RuntimeError("После проверки цель ml_model не в состоянии UP")
    write_json("verification.json", {
        "alert": ALERT_NAME, "threshold": 0.57, "for_seconds": 30,
        "reference_f1": reference["f1"], "age_drift_f1": drift["f1"],
        "scenario_uses_real_drift": True, "temporary_threshold_change": False,
        "events": events, "restored_scenario": "reference", "final_rule_state": resolved["state"],
        "screenshot": screenshot.name,
        "rule_sha256": hashlib.sha256((ROOT / "monitoring/alerts.yml").read_bytes()).hexdigest(),
        "model_sha256": reference["model_sha256"],
        "checks": {"reference_inactive": True, "pending_observed": True,
                   "firing_after_30_seconds": True, "firing_value_matches_real_f1": True,
                   "reference_recovery": True, "target_up_after_check": True},
    })
    print("Проверка пройдена: inactive → pending → firing → inactive; восстановлен reference.")


if __name__ == "__main__":
    main()
