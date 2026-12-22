"""Локальный exporter метрик: модель + истинные метки → F1 → /metrics.

Запуск: .venv/bin/python metrics_server.py
Смена сценария: POST /scenario с JSON {"scenario": "age_drift"}.
"""

import argparse
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Gauge, generate_latest

from train_model import evaluate_predictions, feature_frame


ROOT = Path(__file__).resolve().parent


class ModelMonitor:
    def __init__(self):
        self.lock = threading.RLock()
        self.registry = CollectorRegistry()
        self.metadata = json.loads((ROOT / "data/metadata.json").read_text(encoding="utf-8"))
        manifest = json.loads((ROOT / "data/scenarios/scenario_metadata.json").read_text(encoding="utf-8"))
        expected = json.loads((ROOT / "reports/scenario_metrics.json").read_text(encoding="utf-8"))
        for relative, checksum in manifest["input_sha256"].items():
            if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Изменился {relative}; повторите этапы 2–3")
        self.model = CatBoostClassifier()
        self.model.load_model(str(ROOT / "models/credit_risk.cbm"))
        self.model_hash = manifest["model_sha256"]
        if self.model.feature_names_ != self.metadata["feature_columns"]:
            raise ValueError("Порядок признаков модели не соответствует метаданным")
        self.frames = {"reference": pd.read_parquet(ROOT / "data/reference.parquet")}
        self.frames.update({
            name: pd.read_parquet(ROOT / "data/scenarios" / filename)
            for name, filename in manifest["scenario_files"].items()
        })
        for name in self.frames:
            measured = self.evaluate(name)
            if expected[name]["model_sha256"] != self.model_hash:
                raise ValueError(f"Сохранённые метрики {name} относятся к другой модели")
            for metric in ("f1", "precision", "recall", "accuracy"):
                if not np.isclose(measured[metric], expected[name][metric], atol=1e-14, rtol=0):
                    raise ValueError(f"Не воспроизводится {name}/{metric}; повторите этап 3")
        self.quality_gauges = {
            key: Gauge(f"model_{key}_score", f"Current batch {key}; positive class is bad",
                       registry=self.registry)
            for key in ("f1", "precision", "recall", "accuracy")
        }
        self.rows_gauge = Gauge("model_evaluation_rows", "Rows in the current evaluation batch", registry=self.registry)
        self.timestamp_gauge = Gauge("model_evaluation_timestamp_seconds", "Unix time of the last batch evaluation", registry=self.registry)
        self.scenario_gauge = Gauge("model_active_scenario", "1 for the active scenario, 0 otherwise",
                                    ["scenario"], registry=self.registry)
        self.current = {}
        self.switch("reference")

    def evaluate(self, scenario: str) -> dict:
        frame = self.frames[scenario]
        target = self.metadata["target"]
        if frame[target].isna().any() or not set(frame[target].astype(str)).issubset({"good", "bad"}):
            raise ValueError(f"Некорректные истинные метки в {scenario}")
        prediction = self.model.predict(feature_frame(frame, self.metadata), thread_count=4).reshape(-1).astype(str)
        return evaluate_predictions(frame[target], prediction, self.metadata["positive_class"], self.metadata["favorable_class"])

    def switch(self, scenario: str) -> dict:
        if scenario not in self.frames:
            raise ValueError(f"Неизвестный сценарий: {scenario}. Доступны: {', '.join(self.frames)}")
        with self.lock:
            # F1 вычисляется по данным и новым предсказаниям; готовое число из JSON не публикуется.
            measured = self.evaluate(scenario)
            now = time.time()
            for name, gauge in self.quality_gauges.items():
                gauge.set(measured[name])
            self.rows_gauge.set(measured["rows"])
            self.timestamp_gauge.set(now)
            for name in self.frames:
                self.scenario_gauge.labels(scenario=name).set(int(name == scenario))
            self.current = {
                "scenario": scenario,
                "available_scenarios": list(self.frames),
                "model_sha256": self.model_hash,
                "probability_threshold": float(self.model.get_probability_threshold()),
                "evaluated_at_unix_seconds": now,
                **measured,
            }
            return self.current.copy()

    def status(self) -> dict:
        with self.lock:
            return self.current.copy()

    def metrics(self) -> bytes:
        with self.lock:
            return generate_latest(self.registry)


def make_handler(monitor: ModelMonitor):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, code: int, payload: bytes, content_type: str):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def respond_json(self, code: int, value: dict):
            self.respond(code, (json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8"),
                         "application/json; charset=utf-8")

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/metrics":
                self.respond(200, monitor.metrics(), CONTENT_TYPE_LATEST)
            elif path in ("/", "/status"):
                self.respond_json(200, monitor.status())
            else:
                self.respond_json(404, {"error": "Unknown endpoint"})

        def do_POST(self):
            if urlsplit(self.path).path != "/scenario":
                self.respond_json(404, {"error": "Unknown endpoint"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024:
                    raise ValueError("Ожидается JSON размером от 1 до 1024 байт")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict) or not isinstance(body.get("scenario"), str):
                    raise ValueError('Ожидается JSON вида {"scenario": "age_drift"}')
                status = monitor.switch(body["scenario"])
            except (ValueError, UnicodeDecodeError) as error:
                self.respond_json(400, {"error": str(error)})
                return
            self.respond_json(200, status)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    monitor = ModelMonitor()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(monitor))
    print(f"Метрики: http://127.0.0.1:{args.port}/metrics", flush=True)
    print(f"Состояние: http://127.0.0.1:{args.port}/status", flush=True)
    print(f"Сценарии: {', '.join(monitor.frames)}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
