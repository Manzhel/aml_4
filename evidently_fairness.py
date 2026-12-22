"""Fairness-аудит как пользовательские метрики и тесты Evidently 0.7.x.

Сравнивает reference и current по двум группам sex:
- Demographic Parity Difference: разница долей prediction == "good";
- Equal Opportunity Difference: разница TPR для истинного класса "good".

Порог 0.08 задан только для учебной демонстрации (8 процентных пунктов).
Запуск: python evidently_fairness.py [reference|age_drift|class_balance_drift|combined_drift]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.core.metric_types import (
    BoundTest,
    SingleValueCalculation,
    SingleValueMetric,
)
from evidently.core.report import Context
from evidently.tests import lte

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "reports" / "evidently"
SCENARIOS = ("reference", "age_drift", "class_balance_drift", "combined_drift")
GROUPS = ("female", "male")
FAVORABLE_CLASS = "good"
FAIRNESS_THRESHOLD = 0.08


class FairnessGapMetric(SingleValueMetric):
    """Конфигурация пользовательской метрики межгруппового разрыва."""

    kind: Literal["demographic_parity", "equal_opportunity"]
    group_column: str = "sex"
    target_column: str = "class"
    prediction_column: str = "prediction"
    favorable_class: str = FAVORABLE_CLASS
    group_a: str = "female"
    group_b: str = "male"
    threshold: float = FAIRNESS_THRESHOLD

    def get_bound_tests(self, context: Context) -> list[BoundTest]:
        # Evidently запускает этот тест на значении текущего набора.
        # Условие PASS: абсолютный разрыв не больше threshold.
        return [lte(self.threshold).bind_single(self.get_metric_id())]


class FairnessGapCalculation(SingleValueCalculation[FairnessGapMetric]):
    """Расчёт текущего и reference-значения fairness-метрики."""

    @staticmethod
    def _column(dataset: Dataset, name: str) -> pd.Series:
        return pd.Series(dataset.column(name).data).reset_index(drop=True).astype(str)

    def _gap(self, dataset: Dataset) -> float:
        metric = self.metric
        groups = self._column(dataset, metric.group_column)
        truth = self._column(dataset, metric.target_column)
        prediction = self._column(dataset, metric.prediction_column)

        values: list[float] = []
        for group in (metric.group_a, metric.group_b):
            mask = groups.eq(group)
            if int(mask.sum()) == 0:
                raise ValueError(f"В current/reference отсутствует группа sex={group!r}")

            if metric.kind == "demographic_parity":
                # Доля благоприятных предсказаний среди всех строк группы.
                rate = prediction[mask].eq(metric.favorable_class).mean()
            else:
                # TPR благоприятного класса: P(pred=good | y=good, group).
                favorable_true = mask & truth.eq(metric.favorable_class)
                denominator = int(favorable_true.sum())
                if denominator == 0:
                    raise ValueError(
                        f"Нет истинных наблюдений class={metric.favorable_class!r} "
                        f"для группы sex={group!r}"
                    )
                rate = prediction[favorable_true].eq(metric.favorable_class).mean()

            values.append(float(rate))

        return abs(values[0] - values[1])

    def calculate(
        self,
        context: Context,
        current_data: Dataset,
        reference_data: Optional[Dataset],
    ):
        current_value = self.result(self._gap(current_data))
        reference_value = self.result(self._gap(reference_data)) if reference_data is not None else None
        return current_value, reference_value

    def display_name(self) -> str:
        if self.metric.kind == "demographic_parity":
            return "Fairness: Demographic Parity Difference (female vs male)"
        return "Fairness: Equal Opportunity Difference for good (female vs male)"


def make_dataset(frame: pd.DataFrame) -> Dataset:
    required = ["sex", "class", "prediction"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"В файле отсутствуют обязательные столбцы: {missing}")

    prepared = frame[required].copy()
    if prepared.isna().any().any():
        raise ValueError("В fairness-данных есть пропуски")
    for column in required:
        prepared[column] = prepared[column].astype(str)

    observed_groups = set(prepared["sex"].unique())
    if observed_groups != set(GROUPS):
        raise ValueError(f"Ожидались группы {GROUPS}, получены {sorted(observed_groups)}")

    observed_labels = set(prepared["class"].unique()) | set(prepared["prediction"].unique())
    if not observed_labels.issubset({"good", "bad"}):
        raise ValueError(f"Неожиданные значения классов: {sorted(observed_labels)}")

    return Dataset.from_pandas(
        prepared.reset_index(drop=True),
        data_definition=DataDefinition(categorical_columns=required),
    )


def input_paths(scenario: str) -> tuple[Path, Path]:
    reference_path = ROOT / "reports" / "reference_predictions.parquet"
    if scenario == "reference":
        current_path = reference_path
    else:
        current_path = ROOT / "reports" / "scenarios" / f"{scenario}_predictions.parquet"
    if not reference_path.exists() or not current_path.exists():
        raise FileNotFoundError(
            "Не найдены predictions Parquet. Сначала выполните train_model.py и simulate_drift.py."
        )
    return reference_path, current_path


def run_scenario(scenario: str, threshold: float) -> None:
    reference_path, current_path = input_paths(scenario)
    reference_frame = pd.read_parquet(reference_path)
    current_frame = pd.read_parquet(current_path)

    reference_dataset = make_dataset(reference_frame)
    current_dataset = make_dataset(current_frame)

    report = Report(
        [
            FairnessGapMetric(kind="demographic_parity", threshold=threshold),
            FairnessGapMetric(kind="equal_opportunity", threshold=threshold),
        ],
        include_tests=True,
    )
    snapshot = report.run(current_dataset, reference_dataset)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = OUTPUT_DIR / f"fairness_{scenario}.html"
    json_path = OUTPUT_DIR / f"fairness_{scenario}.json"
    snapshot.save_html(str(html_path))
    snapshot.save_json(str(json_path))

    print(f"\nСценарий: {scenario}")
    print(f"Reference: {reference_path.relative_to(ROOT)}")
    print(f"Current:   {current_path.relative_to(ROOT)}")
    print(f"Порог: {threshold:.3f} ({threshold * 100:.1f} п.п.)")
    print("Результаты тестов Evidently:")
    for test in snapshot.tests_results:
        print(f"  {test.name}: {test.status}")
    print(f"HTML: {html_path}")
    print(f"JSON: {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="?", choices=SCENARIOS, default=None,
                        help="если не задан, обработать все 4 сценария")
    parser.add_argument("--threshold", type=float, default=FAIRNESS_THRESHOLD,
                        help="допустимая абсолютная разница долей; по умолчанию 0.08")
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold должен быть числом от 0 до 1")

    selected = [args.scenario] if args.scenario else list(SCENARIOS)
    for scenario in selected:
        run_scenario(scenario, args.threshold)

    print("\nПроверки fairness через Evidently завершены.")
    print("Fail означает превышение выбранного учебного порога, а не доказательство причинной дискриминации.")


if __name__ == "__main__":
    main()
