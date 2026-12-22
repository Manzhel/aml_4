"""Отчёты Evidently: reference против трёх сценариев дрифта.

Запуск: .venv/bin/python detect_drift.py
Использует локальные результаты этапов 2–3, без обучения модели.
"""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from evidently.presets import DataDriftPreset
from pandas.testing import assert_frame_equal

from train_model import evaluate_predictions, write_json


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "reports/evidently"
P_VALUE_THRESHOLD = 0.05
DATASET_DRIFT_SHARE = 0.50
EXTRA_COLUMNS = ["class", "prediction", "prediction_proba_bad"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_dataset(frame: pd.DataFrame, metadata: dict) -> Dataset:
    columns = metadata["feature_columns"] + EXTRA_COLUMNS
    prepared = frame[columns].copy()
    if prepared.isna().any().any():
        raise ValueError("В данных отчёта есть пропуски")
    categorical = metadata["categorical_features"] + ["class", "prediction"]
    for column in categorical:
        prepared[column] = prepared[column].astype(str)
    # row_id и sex не входят в проверяемые столбцы. Типы задаются явно.
    prepared = prepared.reset_index(drop=True)
    return Dataset.from_pandas(prepared, data_definition=DataDefinition(
        numerical_columns=metadata["numeric_features"] + ["prediction_proba_bad"],
        categorical_columns=categorical,
    ))


def make_report(metadata: dict) -> Report:
    # Автовыбор теста Evidently для малых выборок: KS, chi-square или Z-test.
    # Общий флаг относится только к 20 признакам модели; цель и выходы — отдельно.
    return Report([
        DataDriftPreset(
            columns=metadata["feature_columns"],
            threshold=P_VALUE_THRESHOLD,
            drift_share=DATASET_DRIFT_SHARE,
        ),
        *[ValueDrift(column=column, threshold=P_VALUE_THRESHOLD) for column in EXTRA_COLUMNS],
    ], include_tests=True)


def extract_results(snapshot, scenario: str, features: list[str]) -> tuple[list[dict], dict]:
    exported = snapshot.dict()
    tests = {
        test["metric_config"]["params"]["column"]: test
        for test in exported["tests"]
        if test["metric_config"]["params"]["type"].endswith(":ValueDrift")
    }
    columns = []
    aggregate = None
    for metric in exported["metrics"]:
        config = metric["config"]
        if config["type"].endswith(":DriftedColumnsCount"):
            aggregate = metric["value"]
            continue
        if not config["type"].endswith(":ValueDrift"):
            continue
        column = config["column"]
        test = tests[column]
        if test["status"] not in ("SUCCESS", "FAIL"):
            raise ValueError(f"Не удалось проверить дрифт {column}: {test['status']}")
        # При этих объёмах автотесты возвращают p-value; не считаем расстояние p-value.
        if "p_value" not in config["method"]:
            raise ValueError(f"Изменился метод для {column}: {config['method']}; проверьте пороги")
        score = float(metric["value"])
        if not np.isfinite(score):
            raise ValueError(f"Некорректный результат теста для {column}: {score}")
        columns.append({
            "scenario": scenario,
            "column": column,
            "role": "feature" if column in features else {
                "class": "target", "prediction": "prediction", "prediction_proba_bad": "probability"
            }[column],
            "method": config["method"],
            "p_value": score,
            "threshold": float(config["threshold"]),
            "drift_detected": test["status"] == "FAIL",
        })
    if aggregate is None or len(columns) != len(features) + len(EXTRA_COLUMNS):
        raise ValueError("Неполный результат Evidently")
    drifted = [row["column"] for row in columns if row["role"] == "feature" and row["drift_detected"]]
    if len(drifted) != int(aggregate["count"]):
        raise ValueError("Число изменившихся признаков не совпадает с агрегатом Evidently")
    summary = {
        "drifted_features": drifted,
        "drifted_feature_count": len(drifted),
        "feature_count": len(features),
        "drifted_feature_share": float(aggregate["share"]),
        "dataset_drift_detected": float(aggregate["share"]) >= DATASET_DRIFT_SHARE,
    }
    for column, prefix in [("age", "age"), ("class", "target"),
                           ("prediction", "prediction"), ("prediction_proba_bad", "probability")]:
        result = next(row for row in columns if row["column"] == column)
        summary[f"{prefix}_drift_detected"] = result["drift_detected"]
        summary[f"{prefix}_p_value"] = result["p_value"]
    return columns, summary


def main() -> None:
    metadata = json.loads((ROOT / "data/metadata.json").read_text(encoding="utf-8"))
    manifest_path = ROOT / "data/scenarios/scenario_metadata.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metrics_path = ROOT / "reports/scenario_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    # Проверяем актуальность источников, чтобы не смешать результаты разных запусков.
    for relative, checksum in manifest["input_sha256"].items():
        if sha256(ROOT / relative) != checksum:
            raise ValueError(f"Изменился {relative}; повторите этап 3")
    paths = [ROOT / relative for relative in manifest["input_sha256"]]
    paths.extend([manifest_path, metrics_path])
    reference = pd.read_parquet(ROOT / "data/reference.parquet")
    reference_predictions = pd.read_parquet(ROOT / "reports/reference_predictions.parquet")
    assert_frame_equal(reference_predictions[reference.columns], reference)
    datasets = {}
    for scenario, filename in manifest["scenario_files"].items():
        data_path = ROOT / "data/scenarios" / filename
        predictions_path = ROOT / "reports/scenarios" / f"{scenario}_predictions.parquet"
        paths.extend([data_path, predictions_path])
        current = pd.read_parquet(data_path)
        predictions = pd.read_parquet(predictions_path)
        assert_frame_equal(predictions[current.columns], current)
        datasets[scenario] = predictions
    input_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    for scenario, frame in {"reference": reference_predictions, **datasets}.items():
        measured = evaluate_predictions(frame[metadata["target"]], frame["prediction"],
                                        metadata["positive_class"], metadata["favorable_class"])
        if metrics[scenario]["model_sha256"] != manifest["model_sha256"]:
            raise ValueError(f"Метрики {scenario} относятся к другой модели")
        for key in ("f1", "precision", "recall", "accuracy"):
            if not np.isclose(measured[key], metrics[scenario][key], rtol=0, atol=1e-14):
                raise ValueError(f"Метрика {scenario}/{key} не соответствует предсказаниям")

    OUTPUT_DIR.mkdir(exist_ok=True)
    reference_dataset = make_dataset(reference_predictions, metadata)
    all_columns, summaries = [], []
    for scenario, current in datasets.items():
        print(f"Evidently: reference → {scenario}", flush=True)
        snapshot = make_report(metadata).run(
            current_data=make_dataset(current, metadata),
            reference_data=reference_dataset,
            name=f"Reference vs {scenario}",
        )
        snapshot.save_html(str(OUTPUT_DIR / f"{scenario}.html"))
        snapshot.save_json(str(OUTPUT_DIR / f"{scenario}.json"))
        columns, summary = extract_results(snapshot, scenario, metadata["feature_columns"])
        all_columns.extend(columns)
        summary = {
            "scenario": scenario,
            "reference_rows": len(reference_predictions),
            "current_rows": len(current),
            **summary,
            "reference_f1": metrics["reference"]["f1"],
            **{key: metrics[scenario][key] for key in ("f1", "precision", "recall", "accuracy")},
            "f1_delta_from_reference": metrics[scenario]["f1"] - metrics["reference"]["f1"],
            "html_report": f"{scenario}.html",
        }
        summaries.append(summary)
        print(f"  Признаки: {summary['drifted_features']}; "
              f"цель: {summary['target_drift_detected']}; "
              f"предсказания: {summary['prediction_drift_detected']}", flush=True)

    for relative, checksum in input_hashes.items():
        if sha256(ROOT / relative) != checksum:
            raise RuntimeError(f"Изменился исходный файл: {relative}")
    write_json(OUTPUT_DIR / "drift_summary.json", {"scenarios": summaries})
    csv_summary = [{**row, "drifted_features": ", ".join(row["drifted_features"])} for row in summaries]
    pd.DataFrame(csv_summary).to_csv(OUTPUT_DIR / "drift_summary.csv", index=False)
    pd.DataFrame(all_columns).to_csv(OUTPUT_DIR / "column_drift.csv", index=False)
    write_json(OUTPUT_DIR / "run_metadata.json", {
        "evidently_version": version("evidently"),
        "p_value_threshold": P_VALUE_THRESHOLD,
        "method_selection": "Автоматический выбор Evidently; фактические тесты записаны в column_drift.csv",
        "feature_columns": metadata["feature_columns"],
        "extra_columns": EXTRA_COLUMNS,
        "dataset_drift_share_threshold": DATASET_DRIFT_SHARE,
        "dataset_drift_scope": "Только 20 исходных признаков; цель и выходы модели проверяются отдельно",
        "input_sha256": input_hashes,
        "limitations": [
            "Учебные выборки зависимы: current получены из reference; p-value не следует "
            "интерпретировать как подтверждение на независимых данных.",
            "Проверки по столбцам используют порог 0.05 без поправки на множественные сравнения.",
            "Отсутствие обнаруженного дрифта не доказывает неизменность распределения.",
            "Статистический дрифт и изменение F1 оцениваются отдельно.",
        ],
    })
    print(f"Отчёты и сводные таблицы сохранены: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
