"""Fairness по sex для reference и трёх сценариев дрифта.

Запуск: .venv/bin/python assess_fairness.py
Благоприятный исход — good, положительный класс для F1 — bad.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from train_model import evaluate_predictions, write_json


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "reports/fairness"
GROUPS = ("female", "male")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def divide(numerator, denominator):
    """Неопределённая метрика сохраняется как null, а не как нулевой разрыв."""
    return float(numerator / denominator) if denominator else None


def difference(left, right):
    return float(left - right) if left is not None and right is not None else None


def group_metrics(frame: pd.DataFrame, target: str, bad: str, good: str) -> dict:
    truth = frame[target].astype(str)
    prediction = frame["prediction"].astype(str)
    n = len(frame)
    tp_bad = int(((truth == bad) & (prediction == bad)).sum())
    fp_bad = int(((truth == good) & (prediction == bad)).sum())
    fn_bad = int(((truth == bad) & (prediction == good)).sum())
    tn_bad = int(((truth == good) & (prediction == good)).sum())
    actual_good = int((truth == good).sum())
    predicted_good = int((prediction == good).sum())
    return {
        "rows": n,
        "actual_good": actual_good,
        "actual_bad": n - actual_good,
        "actual_good_share": divide(actual_good, n),
        "predicted_good": predicted_good,
        "correct_good": tn_bad,
        "tn_bad": tn_bad,
        "fp_bad": fp_bad,
        "fn_bad": fn_bad,
        "tp_bad": tp_bad,
        "f1_bad": divide(2 * tp_bad, 2 * tp_bad + fp_bad + fn_bad),
        "selection_rate_good": divide(predicted_good, n),
        "tpr_good": divide(tn_bad, actual_good),
        "selection_rate_one_case_pp": divide(100, n),
        "tpr_good_one_case_pp": divide(100, actual_good),
    }


def summarize(scenario: str, by_group: dict) -> dict:
    female, male = by_group["female"], by_group["male"]
    result = {
        "scenario": scenario,
        "female_rows": female["rows"],
        "male_rows": male["rows"],
        "female_actual_good": female["actual_good"],
        "male_actual_good": male["actual_good"],
    }
    for metric, gap_name in [
        ("selection_rate_good", "demographic_parity_difference"),
        ("tpr_good", "equal_opportunity_difference_good"),
        ("f1_bad", "f1_bad_absolute_gap"),
    ]:
        signed = difference(female[metric], male[metric])
        result[f"{metric}_female_minus_male"] = signed
        result[gap_name] = abs(signed) if signed is not None else None
    return result


def main() -> None:
    metadata = json.loads((ROOT / "data/metadata.json").read_text(encoding="utf-8"))
    manifest_path = ROOT / "data/scenarios/scenario_metadata.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metrics_path = ROOT / "reports/scenario_metrics.json"
    overall_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for relative, checksum in manifest["input_sha256"].items():
        if sha256(ROOT / relative) != checksum:
            raise ValueError(f"Изменился {relative}; повторите этап 3")
    input_paths = [ROOT / relative for relative in manifest["input_sha256"]]
    input_paths.extend([manifest_path, metrics_path])
    frames = {}
    for scenario in ["reference", *manifest["scenario_files"]]:
        if scenario == "reference":
            data_path = ROOT / "data/reference.parquet"
            prediction_path = ROOT / "reports/reference_predictions.parquet"
        else:
            data_path = ROOT / "data/scenarios" / manifest["scenario_files"][scenario]
            prediction_path = ROOT / "reports/scenarios" / f"{scenario}_predictions.parquet"
        raw = pd.read_parquet(data_path)
        frame = pd.read_parquet(prediction_path)
        assert_frame_equal(frame[raw.columns], raw)
        if not frame.index.is_unique:
            raise ValueError(f"Повторяющиеся row_id в {scenario}")
        if frame[[metadata["target"], "prediction", "sex"]].isna().any().any():
            raise ValueError(f"Пропуски в метках или группах {scenario}")
        if set(frame["sex"]) != set(GROUPS):
            raise ValueError(f"Ожидались две группы female/male в {scenario}")
        mapped = frame["personal_status"].astype(str).map(metadata["sex_mapping"])
        if not mapped.equals(frame["sex"].astype(str)):
            raise ValueError(f"sex не соответствует personal_status в {scenario}")
        for column in (metadata["target"], "prediction"):
            if not set(frame[column].astype(str)).issubset({metadata["positive_class"], metadata["favorable_class"]}):
                raise ValueError(f"Неожиданные метки {column} в {scenario}")
        measured = evaluate_predictions(frame[metadata["target"]], frame["prediction"],
                                        metadata["positive_class"], metadata["favorable_class"])
        if overall_metrics[scenario]["model_sha256"] != manifest["model_sha256"]:
            raise ValueError(f"Метрики {scenario} относятся к другой модели")
        for key in ("f1", "precision", "recall", "accuracy"):
            if not np.isclose(measured[key], overall_metrics[scenario][key], atol=1e-14, rtol=0):
                raise ValueError(f"Метрика {scenario}/{key} не соответствует предсказаниям")
        frames[scenario] = frame
        input_paths.extend([data_path, prediction_path])
    input_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in input_paths}

    group_rows, summary_rows = [], []
    reference_groups, reference_summary = None, None
    for scenario, frame in frames.items():
        by_group = {
            group: group_metrics(frame.loc[frame["sex"] == group], metadata["target"],
                                 metadata["positive_class"], metadata["favorable_class"])
            for group in GROUPS
        }
        summary = summarize(scenario, by_group)
        if scenario == "reference":
            reference_groups, reference_summary = by_group, summary.copy()
        for group, values in by_group.items():
            row = {"scenario": scenario, "sex": group, **values}
            for metric in ("f1_bad", "selection_rate_good", "tpr_good"):
                row[f"{metric}_delta_from_reference"] = difference(values[metric], reference_groups[group][metric])
            group_rows.append(row)
        for metric in ("demographic_parity_difference", "equal_opportunity_difference_good", "f1_bad_absolute_gap"):
            summary[f"{metric}_delta_from_reference"] = difference(summary[metric], reference_summary[metric])
        summary_rows.append(summary)

    for relative, checksum in input_hashes.items():
        if sha256(ROOT / relative) != checksum:
            raise RuntimeError(f"Изменился исходный файл: {relative}")
    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(group_rows).to_csv(OUTPUT_DIR / "group_metrics.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "fairness_summary.csv", index=False)
    write_json(OUTPUT_DIR / "fairness_results.json", {"groups": group_rows, "summary": summary_rows})
    write_json(OUTPUT_DIR / "run_metadata.json", {
        "sensitive_attribute": "sex",
        "groups": list(GROUPS),
        "f1_positive_class": metadata["positive_class"],
        "favorable_class": metadata["favorable_class"],
        "selection_rate_good": "Число prediction=good / число строк группы",
        "tpr_good": "Число class=good и prediction=good / число class=good в группе",
        "demographic_parity_difference": "max(selection_rate_good) - min(selection_rate_good)",
        "equal_opportunity_difference_good": "max(tpr_good) - min(tpr_good)",
        "signed_gap_direction": "female минус male; положительное значение означает больший показатель у female",
        "rate_units": "Доли 0..1; умножение на 100 переводит разность долей в процентные пункты",
        "one_case_pp": "Изменение доли в процентных пунктах при изменении одного предсказания, знаменатель фиксирован",
        "undefined_metrics": "При нулевом знаменателе null в JSON и пустое поле в CSV",
        "probability_threshold": 0.5,
        "model_sha256": manifest["model_sha256"],
        "input_sha256": input_hashes,
        "interpretation": [
            "Различия описательные; бинарный вердикт о справедливости и порог допустимого разрыва не задаются.",
            "Группы имеют разный состав и размеры; различия не доказывают причинное влияние пола.",
            "Сценарии получены из reference и не являются независимыми выборками новых клиентов.",
            "Отдельный sex не входит в признаки модели, но исходный personal_status содержит информацию о поле.",
            "Благоприятное решение good — учебная интерпретация предсказания, не запись фактической выдачи кредита.",
        ],
    })
    print(pd.DataFrame(group_rows)[[
        "scenario", "sex", "rows", "actual_good", "predicted_good", "correct_good",
        "f1_bad", "selection_rate_good", "tpr_good", "tpr_good_one_case_pp"
    ]].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nРазрывы между группами:")
    print(pd.DataFrame(summary_rows)[[
        "scenario", "selection_rate_good_female_minus_male", "demographic_parity_difference",
        "tpr_good_female_minus_male", "equal_opportunity_difference_good"
    ]].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nРезультаты сохранены: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
