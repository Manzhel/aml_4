"""Управление локальными процессами Python exporter и Prometheus.

Поддерживаемые оболочки: macOS Terminal и Linux shell (включая Ubuntu в WSL2).
Prometheus можно задать переменной PROMETHEUS_DIR или добавить в PATH.
"""

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".runtime"
STATE_FILE = RUNTIME / "processes.json"


def find_binary(name: str) -> Path:
    """Найти бинарный файл Prometheus по env, в популярных папках или PATH."""
    executable = name
    if os.name == "nt":
        executable = f"{name}.exe"

    env_dir = os.environ.get("PROMETHEUS_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser() / executable)

    candidates.extend([
        ROOT / "tools" / executable,
        ROOT / "prometheus" / executable,
        ROOT.parent / "prometheus" / executable,
    ])

    # Допускаем распакованные папки вида prometheus-3.x.y.linux-amd64.
    candidates.extend(sorted(ROOT.parent.glob(f"prometheus-*/{executable}")))

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    on_path = shutil.which(name)
    if on_path:
        return Path(on_path).resolve()

    raise FileNotFoundError(
        f"Не найден {executable}. Скачайте Prometheus, распакуйте архив и задайте "
        "PROMETHEUS_DIR как путь к папке с prometheus и promtool. "
        "Либо добавьте бинарные файлы в PATH."
    )


def matches(record: dict) -> bool:
    if os.name == "nt":
        # Рекомендуемый сценарий Windows — запуск из WSL2, поэтому здесь не используем tasklist.
        return False
    result = subprocess.run(
        ["ps", "-p", str(record["pid"]), "-o", "command="],
        capture_output=True, text=True,
    )
    return result.returncode == 0 and record["marker"] in result.stdout


def load_state() -> dict:
    return json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.exists() else {}


def wait_ready(url: str, process: subprocess.Popen, timeout: int = 35) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"Процесс завершился с кодом {process.returncode}; проверьте .runtime/*.log"
            )
        try:
            with urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError, OSError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f"Не дождались готовности {url}; проверьте .runtime/*.log")


def start() -> None:
    if os.name == "nt":
        raise RuntimeError("Запускайте проект из Ubuntu/WSL2, а не из обычного cmd/PowerShell.")
    if any(matches(record) for record in load_state().values()):
        raise RuntimeError("Процессы проекта уже запущены. Используйте status или stop.")

    for port in (8000, 9090):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Порт {port} занят. Остановите процесс, использующий этот порт.")

    prometheus = find_binary("prometheus")
    promtool = find_binary("promtool")
    config = ROOT / "monitoring" / "prometheus.yml"
    checked = subprocess.run(
        [str(promtool), "check", "config", str(config)],
        cwd=ROOT, capture_output=True, text=True,
    )
    if checked.returncode:
        raise RuntimeError(f"Проверка конфигурации не пройдена:\n{checked.stdout}{checked.stderr}")

    RUNTIME.mkdir(exist_ok=True)
    commands = {
        "metrics_server": (
            [sys.executable, "-u", str(ROOT / "metrics_server.py")],
            str(ROOT / "metrics_server.py"),
            "http://127.0.0.1:8000/status",
        ),
        "prometheus": (
            [str(prometheus), f"--config.file={config}",
             f"--storage.tsdb.path={RUNTIME / 'prometheus'}",
             "--web.listen-address=127.0.0.1:9090", "--web.enable-lifecycle"],
            f"--config.file={config}",
            "http://127.0.0.1:9090/-/ready",
        ),
    }

    state, started = {}, []
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    try:
        for name, (command, marker, url) in commands.items():
            log_path = RUNTIME / f"{name}.log"
            with log_path.open("a", encoding="utf-8") as log:
                process = subprocess.Popen(
                    command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
            started.append(process)
            state[name] = {"pid": process.pid, "marker": marker, "ready_url": url}
            wait_ready(url, process)
        STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:
        for process in reversed(started):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
        raise
    status()


def stop() -> None:
    for name, record in reversed(list(load_state().items())):
        if not matches(record):
            print(f"{name}: процесс уже остановлен или PID принадлежит другой команде")
            continue
        os.kill(record["pid"], signal.SIGTERM)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and matches(record):
            time.sleep(0.25)
        if matches(record):
            raise RuntimeError(f"{name}: не завершился; журнал .runtime/{name}.log")
        print(f"{name}: остановлен")
    STATE_FILE.unlink(missing_ok=True)


def status() -> None:
    state = load_state()
    if not state:
        print("Процессы мониторинга проекта не запущены через monitoring_control.py")
    for name, record in state.items():
        running = matches(record)
        print(f"{name}: {'работает' if running else 'остановлен'}; PID {record['pid']}")
    if state.get("metrics_server") and matches(state["metrics_server"]):
        with urlopen("http://127.0.0.1:8000/status", timeout=3) as response:
            data = json.load(response)
        print(f"Сценарий: {data['scenario']}; F1_bad: {data['f1']:.6f}")
    if state.get("prometheus") and matches(state["prometheus"]):
        print("Prometheus: http://127.0.0.1:9090")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop", "status"])
    args = parser.parse_args()
    try:
        {"start": start, "stop": stop, "status": status}[args.action]()
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
