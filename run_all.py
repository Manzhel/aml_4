"""Полная воспроизводимая проверка проекта.

.venv/bin/python run_all.py --with-monitoring
Без флага выполняются только эксперименты и статические проверки Prometheus.
С флагом процессы проекта перезапускаются, затем проверяются сбор и алерт.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from monitoring_control import find_binary


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-monitoring", action="store_true")
    args = parser.parse_args()
    output = ROOT / "reports/validation"
    output.mkdir(parents=True, exist_ok=True)
    try:
        promtool = find_binary("promtool")
    except FileNotFoundError as error:
        parser.exit(1, f"{error}\n")
    commands = []
    if args.with_monitoring:
        commands.append(("Остановка процессов проекта", [sys.executable, "monitoring_control.py", "stop"]))
    commands.append(("Зависимости окружения", [sys.executable, "-m", "pip", "--cache-dir", str(ROOT / ".cache/pip"), "check"]))
    commands.extend((script, [sys.executable, script]) for script in [
        "prepare_data.py", "train_model.py", "simulate_drift.py", "detect_drift.py", "assess_fairness.py", "evidently_fairness.py"
    ])
    commands.extend([
        ("Конфигурация Prometheus", [str(promtool), "check", "config", "monitoring/prometheus.yml"]),
        ("Тесты правила алерта", [str(promtool), "test", "rules", "monitoring/alerts.test.yml"]),
    ])
    if args.with_monitoring:
        commands.extend((script, [sys.executable, *arguments]) for script, arguments in [
            ("Запуск мониторинга", ["monitoring_control.py", "start"]),
            ("Проверка сбора метрик", ["verify_monitoring.py"]),
            ("Проверка алерта", ["verify_alert.py"]),
            ("Итоговое состояние", ["monitoring_control.py", "status"]),
        ])
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    started = datetime.now(timezone.utc).isoformat()
    results = []
    with (output / "full_run.log").open("w", encoding="utf-8") as log:
        for title, command in commands:
            print(f"Проверка: {title}", flush=True)
            log.write(f"\n=== {title} ===\n{command!r}\n")
            log.flush()
            begin = time.monotonic()
            completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            results.append({"step": title, "command": command, "exit_code": completed.returncode,
                            "duration_seconds": round(time.monotonic() - begin, 3)})
            if completed.returncode:
                break
            print("  OK", flush=True)
    success = len(results) == len(commands) and all(result["exit_code"] == 0 for result in results)
    (output / "full_run.json").write_text(json.dumps({
        "started_at_utc": started, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "with_monitoring": args.with_monitoring,
        "success": success, "steps": results,
        "environment_note": "Проверка в существующем закреплённом окружении; повторная установка зависимостей не выполнялась.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not success:
        parser.exit(1, f"Проверка не завершена. Подробности: {output / 'full_run.log'}\n")
    print(f"Все {len(results)} проверок пройдены. Журнал: {output / 'full_run.log'}")


if __name__ == "__main__":
    main()
