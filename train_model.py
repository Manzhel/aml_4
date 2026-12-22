"""Обучение CatBoost и оценка исходного качества на reference.

Запуск: .venv/bin/python train_model.py
Reference используется только для оценки после обучения.
"""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


def feature_frame(frame: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """Выбрать признаки в установленном порядке и подготовить категории."""
    features = frame[metadata["feature_columns"]].copy()
    if features.isna().any().any():
        raise ValueError("В признаках есть пропуски; требуется явная обработка")
    for column in metadata["categorical_features"]:
        features[column] = features[column].astype(str)
    return features


def evaluate_predictions(y_true, y_pred, positive_class="bad", negative_class="good") -> dict:
    """Все бинарные метрики явно используют bad как положительный класс."""
    labels = [negative_class, positive_class]
    return {
        "rows": len(y_true),
        "positive_class": positive_class,
        "f1": float(f1_score(y_true, y_pred, pos_label=positive_class, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, pos_label=positive_class, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=positive_class, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "actual_positive": int(np.count_nonzero(np.asarray(y_true) == positive_class)),
        "predicted_positive": int(np.count_nonzero(np.asarray(y_pred) == positive_class)),
        "confusion_matrix": {
            "labels": labels,
            "rows": "true class",
            "columns": "predicted class",
            "values": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        },
    }


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    metadata = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    reference = pd.read_parquet(DATA_DIR / "reference.parquet")
    if not train.index.is_unique or not reference.index.is_unique:
        raise ValueError("Идентификаторы строк должны быть уникальными внутри выборок")
    if not train.index.intersection(reference.index).empty:
        raise ValueError("Train и reference содержат общие исходные строки")

    positive = metadata["positive_class"]
    negative = metadata["favorable_class"]
    target = metadata["target"]
    for name, frame in [("train", train), ("reference", reference)]:
        if frame[target].isna().any() or set(frame[target].astype(str)) != {negative, positive}:
            raise ValueError(f"Неожиданные целевые метки в {name}")
    if {target, "sex", metadata["index_column"]}.intersection(metadata["feature_columns"]):
        raise ValueError("Цель и служебные столбцы не должны входить в признаки")

    # Параметры фиксируем заранее; подбор и ранняя остановка на reference не проводятся.
    params = {
        "iterations": 400,
        "depth": 5,
        "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "loss_function": "Logloss",
        "class_names": [negative, positive],
        "random_seed": metadata["random_state"],
        "task_type": "CPU",
        "thread_count": 4,
        "allow_writing_files": False,
        "use_best_model": False,
        "verbose": 100,
    }
    X_train = feature_frame(train, metadata)
    model = CatBoostClassifier(**params)
    print(f"Обучение CatBoost: {len(train)} строк, {len(X_train.columns)} признаков", flush=True)
    model.fit(X_train, train[target], cat_features=metadata["categorical_features"])

    X_reference = feature_frame(reference, metadata)
    predicted = model.predict(X_reference).reshape(-1).astype(str)
    positive_index = list(model.classes_).index(positive)
    probability_bad = model.predict_proba(X_reference)[:, positive_index]
    metrics = evaluate_predictions(reference[target], predicted, positive, negative)
    metrics["scenario"] = "reference"
    metrics["probability_threshold"] = float(model.get_probability_threshold())

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / "credit_risk.cbm"
    model.save_model(str(model_path), format="cbm")
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    metrics["model_sha256"] = model_hash

    predictions = reference.copy()
    predictions["prediction"] = predicted
    predictions["prediction_proba_bad"] = probability_bad
    predictions.to_parquet(REPORT_DIR / "reference_predictions.parquet")
    predictions.to_csv(REPORT_DIR / "reference_predictions.csv", index=True)
    write_json(REPORT_DIR / "baseline_metrics.json", metrics)
    matrix = metrics["confusion_matrix"]
    pd.DataFrame(
        matrix["values"],
        index=pd.Index(matrix["labels"], name="true_class"),
        columns=[f"predicted_{label}" for label in matrix["labels"]],
    ).to_csv(REPORT_DIR / "baseline_confusion_matrix.csv")
    write_json(MODEL_DIR / "model_metadata.json", {
        "model_file": model_path.name,
        "model_sha256": model_hash,
        "python_version": platform.python_version(),
        "package_versions": {
            name: version(name) for name in ("catboost", "pandas", "scikit-learn", "numpy")
        },
        "training_parameters": params,
        "resolved_parameters": model.get_all_params(),
        "feature_columns": metadata["feature_columns"],
        "categorical_features": metadata["categorical_features"],
        "target": target,
        "positive_class": positive,
        "class_order": list(model.classes_),
        "probability_threshold": float(model.get_probability_threshold()),
        "training_rows": len(train),
        "reference_rows": len(reference),
        "reference_usage": "Только итоговая оценка, без подбора параметров и ранней остановки",
        "input_sha256": {
            name: hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest()
            for name in ("train.parquet", "reference.parquet", "metadata.json")
        },
    })
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Модель: {model_path}\nРезультаты: {REPORT_DIR}")


if __name__ == "__main__":
    main()
