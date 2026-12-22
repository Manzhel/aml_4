"""Три сценария дрифта и оценка сохранённой модели без переобучения.

Запуск: .venv/bin/python simulate_drift.py
Исходные reference, train и модель не изменяются.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from train_model import evaluate_predictions, feature_frame, write_json


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
RANDOM_STATE = 42
AGE_SHIFT_YEARS = 5
CLASS_DRIFT_ROWS = 150
BAD_SHARE = 0.60


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create_scenarios(reference: pd.DataFrame, target: str, positive: str) -> dict:
    """Переотбор выполняется по истинным классам, без учёта предсказаний."""
    age_drift = reference.copy()
    age_drift["age"] = age_drift["age"] + AGE_SHIFT_YEARS

    bad_rows = reference.loc[reference[target] == positive]
    good_rows = reference.loc[reference[target] != positive]
    n_bad = round(CLASS_DRIFT_ROWS * BAD_SHARE)
    n_good = CLASS_DRIFT_ROWS - n_bad
    if n_bad > len(bad_rows) or n_good > len(good_rows):
        raise ValueError("Для выбранного размера и баланса недостаточно строк без повторов")
    class_drift = pd.concat([
        bad_rows.sample(n=n_bad, replace=False, random_state=RANDOM_STATE),
        good_rows.sample(n=n_good, replace=False, random_state=RANDOM_STATE),
    ]).sample(frac=1, random_state=RANDOM_STATE)

    combined = class_drift.copy()
    combined["age"] = combined["age"] + AGE_SHIFT_YEARS
    return {
        "age_drift": age_drift,
        "class_balance_drift": class_drift,
        "combined_drift": combined,
    }


def distribution(frame: pd.DataFrame, target: str, positive: str) -> dict:
    return {
        "rows": len(frame),
        "bad_count": int((frame[target] == positive).sum()),
        "bad_share": float((frame[target] == positive).mean()),
        "mean_age": float(frame["age"].mean()),
        "min_age": float(frame["age"].min()),
        "max_age": float(frame["age"].max()),
        "unique_source_rows": int(frame.index.nunique()),
        "sex_counts": {str(k): int(v) for k, v in frame["sex"].value_counts().items()},
    }


def main() -> None:
    metadata = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    model_metadata = json.loads((ROOT / "models/model_metadata.json").read_text(encoding="utf-8"))
    baseline = json.loads((REPORT_DIR / "baseline_metrics.json").read_text(encoding="utf-8"))
    model_path = ROOT / "models/credit_risk.cbm"
    protected_paths = [
        model_path, ROOT / "models/model_metadata.json",
        REPORT_DIR / "baseline_metrics.json", REPORT_DIR / "reference_predictions.parquet",
        DATA_DIR / "train.parquet", DATA_DIR / "reference.parquet", DATA_DIR / "metadata.json",
    ]
    protected_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in protected_paths}
    model_hash = sha256(model_path)
    if model_hash != baseline["model_sha256"] or model_hash != model_metadata["model_sha256"]:
        raise ValueError("Модель не соответствует исходным результатам; повторите этап 2")
    for name, checksum in model_metadata["input_sha256"].items():
        if sha256(DATA_DIR / name) != checksum:
            raise ValueError(f"Изменился {name}; повторите этап 2 перед созданием сценариев")

    reference = pd.read_parquet(DATA_DIR / "reference.parquet")
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    if not reference.index.is_unique or not reference.index.intersection(train.index).empty:
        raise ValueError("Некорректные идентификаторы исходных выборок")
    target, positive = metadata["target"], metadata["positive_class"]
    negative = metadata["favorable_class"]
    model = CatBoostClassifier()
    model.load_model(str(model_path))
    if model.feature_names_ != metadata["feature_columns"]:
        raise ValueError("Список признаков не соответствует сохранённой модели")
    positive_index = list(model.classes_).index(positive)

    scenarios = create_scenarios(reference, target, positive)
    scenario_dir = DATA_DIR / "scenarios"
    output_dir = REPORT_DIR / "scenarios"
    scenario_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    all_metrics = {}
    distributions = {}
    comparison = []
    for name, frame in {"reference": reference, **scenarios}.items():
        if not frame.index.is_unique or not frame.index.intersection(train.index).empty:
            raise ValueError(f"Повторяющиеся строки или строки train в сценарии {name}")
        features = feature_frame(frame, metadata)
        prediction = model.predict(features).reshape(-1).astype(str)
        probability = model.predict_proba(features)[:, positive_index]
        metrics = evaluate_predictions(frame[target], prediction, positive, negative)
        metrics.update({
            "scenario": name,
            "model_sha256": model_hash,
            "probability_threshold": float(model.get_probability_threshold()),
            "f1_delta_from_reference": metrics["f1"] - baseline["f1"],
        })
        if name == "reference":
            for key in ("f1", "precision", "recall", "accuracy"):
                if not np.isclose(metrics[key], baseline[key], rtol=0, atol=1e-14):
                    raise ValueError(f"Исходная метрика {key} не воспроизводится")
        else:
            frame.to_parquet(scenario_dir / f"{name}.parquet")
            frame.to_csv(scenario_dir / f"{name}.csv", index=True)
            predictions = frame.copy()
            predictions["prediction"] = prediction
            predictions["prediction_proba_bad"] = probability
            predictions.to_parquet(output_dir / f"{name}_predictions.parquet")
            predictions.to_csv(output_dir / f"{name}_predictions.csv", index=True)
            write_json(output_dir / f"{name}_metrics.json", metrics)
            matrix = metrics["confusion_matrix"]
            pd.DataFrame(
                matrix["values"],
                index=pd.Index(matrix["labels"], name="true_class"),
                columns=[f"predicted_{label}" for label in matrix["labels"]],
            ).to_csv(output_dir / f"{name}_confusion_matrix.csv")

        distributions[name] = distribution(frame, target, positive)
        all_metrics[name] = metrics
        comparison.append({
            "scenario": name,
            "rows": len(frame),
            "bad_share": distributions[name]["bad_share"],
            "mean_age": distributions[name]["mean_age"],
            **{key: metrics[key] for key in (
                "f1", "precision", "recall", "accuracy", "f1_delta_from_reference"
            )},
        })

    for path in protected_paths:
        if sha256(path) != protected_hashes[str(path.relative_to(ROOT))]:
            raise RuntimeError(f"Изменился исходный файл: {path}")
    write_json(REPORT_DIR / "scenario_metrics.json", all_metrics)
    table = pd.DataFrame(comparison)
    table.to_csv(REPORT_DIR / "scenario_comparison.csv", index=False)
    write_json(scenario_dir / "scenario_metadata.json", {
        "random_state": RANDOM_STATE,
        "age_shift_years": AGE_SHIFT_YEARS,
        "class_drift_rows": CLASS_DRIFT_ROWS,
        "class_drift_bad_share": BAD_SHARE,
        "sampling_with_replacement": False,
        "sampling_source": "data/reference.parquet",
        "selection_uses_predictions": False,
        "source_index": "row_id — идентификатор исходной строки reference",
        "combined_source": "Те же строки и порядок, что у class_balance_drift, с age +5",
        "labels": "Истинные метки class сохраняются при переотборе и сдвиге возраста",
        "interpretation": "Переотбор по class может менять распределения связанных признаков. "
        "Выборки зависимы, размер class/combined меньше reference; "
        "изменения метрик — описание учебных сценариев, не независимая оценка на новых клиентах.",
        "model_sha256": model_hash,
        "input_sha256": protected_hashes,
        "distributions": distributions,
        "scenario_files": {name: f"{name}.parquet" for name in scenarios},
    })
    print(table.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nСценарии: {scenario_dir}\nСравнение: {REPORT_DIR / 'scenario_comparison.csv'}")


if __name__ == "__main__":
    main()
