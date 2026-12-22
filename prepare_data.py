"""Загрузка credit-g, проверка данных и сохранение train/reference.

Запуск: .venv/bin/python prepare_data.py
Все пути определяются относительно этого файла, а не текущей папки терминала.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RANDOM_STATE = 42
REFERENCE_SIZE = 0.30
TARGET = "class"
SEX_BY_STATUS = {
    "male div/sep": "male",
    "female div/dep/mar": "female",
    "male single": "male",
    "male mar/wid": "male",
    "female single": "female",
}


def counts(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts().items()}


def describe_split(frame: pd.DataFrame) -> dict:
    return {
        "rows": len(frame),
        "class_counts": counts(frame[TARGET]),
        "class_proportions": {
            str(key): float(value)
            for key, value in frame[TARGET].value_counts(normalize=True).items()
        },
        "sex_counts": counts(frame["sex"]),
        "sex_by_class": {
            str(sex): counts(group[TARGET])
            for sex, group in frame.groupby("sex", observed=True)
        },
    }


def main() -> None:
    print("Загрузка credit-g, версия 1, из OpenML (повторные запуски используют кеш)...", flush=True)
    dataset = fetch_openml(
        name="credit-g",
        version=1,
        as_frame=True,
        data_home=str(ROOT / ".cache" / "sklearn"),
        parser="auto",
    )
    frame = dataset.frame.copy()
    if frame.shape != (1000, 21):
        raise ValueError(f"Неожиданный размер credit-g: {frame.shape}")
    if set(frame[TARGET].dropna().astype(str)) != {"good", "bad"}:
        raise ValueError("Неожиданные значения целевого класса")
    missing = {column: int(value) for column, value in frame.isna().sum().items()}
    if any(missing.values()):
        raise ValueError(f"В данных есть пропуски; требуется явная обработка: {missing}")

    feature_columns = list(dataset.data.columns)
    categorical_features = list(dataset.data.select_dtypes(exclude="number").columns)
    numeric_features = list(dataset.data.select_dtypes(include="number").columns)
    original_dtypes = {column: str(dtype) for column, dtype in frame.dtypes.items()}
    statuses = set(frame["personal_status"].astype(str))
    unknown = statuses - SEX_BY_STATUS.keys()
    if unknown:
        raise ValueError(f"Неизвестные категории personal_status: {sorted(unknown)}")
    frame["sex"] = frame["personal_status"].astype(str).map(SEX_BY_STATUS)
    # Стабильный идентификатор исходной строки: для проверки отсутствия пересечений.
    frame.index = pd.Index(range(len(frame)), name="row_id")

    train, reference = train_test_split(
        frame,
        test_size=REFERENCE_SIZE,
        random_state=RANDOM_STATE,
        stratify=frame[TARGET],
    )
    if not train.index.intersection(reference.index).empty:
        raise ValueError("Train и reference содержат общие исходные строки")
    if len(train) + len(reference) != len(frame):
        raise ValueError("При разбиении потеряны строки")

    metadata = {
        "dataset": "credit-g",
        "version": 1,
        "openml_data_id": int(dataset.details["id"]),
        "source_url": dataset.url,
        "random_state": RANDOM_STATE,
        "reference_size": REFERENCE_SIZE,
        "stratify": TARGET,
        "target": TARGET,
        "positive_class": "bad",
        "favorable_class": "good",
        "feature_columns": feature_columns,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "audit_columns": ["sex"],
        "index_column": "row_id",
        "sex_mapping": SEX_BY_STATUS,
        "sex_usage": "sex используется для fairness; не входит в feature_columns. "
        "Исходный personal_status сохранён среди признаков и также содержит пол.",
    }
    summary = {
        "original_shape": list(dataset.frame.shape),
        "original_dtypes": original_dtypes,
        "missing_by_column": missing,
        "duplicate_rows": int(dataset.frame.duplicated().sum()),
        "personal_status_counts": counts(frame["personal_status"]),
        "age": {
            "min": float(frame["age"].min()),
            "max": float(frame["age"].max()),
            "mean": float(frame["age"].mean()),
        },
        "full": describe_split(frame),
        "train": describe_split(train),
        "reference": describe_split(reference),
        "overlapping_row_ids": len(train.index.intersection(reference.index)),
    }

    DATA_DIR.mkdir(exist_ok=True)
    frame.to_parquet(DATA_DIR / "credit_g.parquet")
    train.to_parquet(DATA_DIR / "train.parquet")
    reference.to_parquet(DATA_DIR / "reference.parquet")
    # CSV — для просмотра; Parquet — для работы с сохранёнными типами и индексом.
    frame.to_csv(DATA_DIR / "credit_g.csv", index=True)
    for name, value in [("metadata.json", metadata), ("data_summary.json", summary)]:
        (DATA_DIR / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps({key: summary[key] for key in ("full", "train", "reference")},
                     ensure_ascii=False, indent=2))
    print(f"Данные и результаты проверки сохранены в {DATA_DIR}")


if __name__ == "__main__":
    main()
