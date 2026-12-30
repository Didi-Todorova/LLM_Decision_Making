
from pathlib import Path
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def calculate_metrics(y_true, y_pred):
    """Изчислява метриките за един модел."""

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    # Матрица на разходите:
    # FP = 1, FN = 5
    total_cost = fp * 1 + fn * 5

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "cost": total_cost
    }


def main():
    project_root = Path(__file__).resolve().parents[1]

    input_file = (
        project_root
        / "results"
        / "predictions"
        / "standardized_predictions_all_models.csv"
    )

    output_dir = project_root / "results" / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("1. Зареждане на стандартизираните предсказания...")

    data = pd.read_csv(input_file)

    print("2. Изчисляване на метриките...")

    results = []

    for model_name, group in data.groupby("model"):

        metrics = calculate_metrics(
            group["actual"],
            group["predicted"]
        )

        metrics["model"] = model_name

        results.append(metrics)

    results_df = pd.DataFrame(results)

    columns = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "TN",
        "FP",
        "FN",
        "TP",
        "cost"
    ]

    results_df = results_df[columns]

    output_file = output_dir / "all_models_comparison.csv"

    results_df.to_csv(output_file, index=False)

    print("\nРезултати от сравнението:")
    print(results_df.to_string(index=False))

    print("\nФайлът е запазен в:")
    print(output_file)


if __name__ == "__main__":
    main()
