"""Переключить сценарий уже работающего сервиса метрик."""

import argparse
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=["reference", "age_drift", "class_balance_drift", "combined_drift"])
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    request = Request(
        f"http://127.0.0.1:{args.port}/scenario",
        data=json.dumps({"scenario": args.scenario}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urlopen(request, timeout=15) as response:
            status = json.load(response)
    except HTTPError as error:
        parser.exit(1, f"Ошибка сервиса: {error.read().decode('utf-8')}\n")
    except URLError as error:
        parser.exit(1, f"Сервис недоступен. Сначала запустите metrics_server.py. Причина: {error.reason}\n")
    print(f"Сценарий: {status['scenario']}; строк: {status['rows']}; "
          f"F1_bad: {status['f1']:.6f}; precision: {status['precision']:.6f}; recall: {status['recall']:.6f}")


if __name__ == "__main__":
    main()
