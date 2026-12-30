
from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "cost": fp + 5 * fn
    }


def main():
    project_root = Path(__file__).resolve().parents[1]

    print("1. Зареждане на тестовите данни...")

    test_file = (
        project_root / "data" / "processed" / "test.csv"
    )

    test_data = pd.read_csv(test_file)

    X_test = test_data.drop(
        columns=["target", "sample_id"]
    )
    y_test = test_data["target"]
    sample_ids = test_data["sample_id"]

    models_dir = project_root / "results" / "models"

    model_files = {
        "Logistic Regression (tuned)": (
            models_dir / "logistic_regression_tuned.joblib"
        ),
        "Random Forest (tuned)": (
            models_dir / "random_forest_tuned.joblib"
        )
    }

    print("2. Зареждане на оптимизираните модели...")

    results = []
    predictions = pd.DataFrame({
        "sample_id": sample_ids,
        "actual": y_test
    })

    for model_name, model_file in model_files.items():

        model = joblib.load(model_file)

        print(f"\nОценяване: {model_name}")

        y_pred = model.predict(X_test)

        metrics = calculate_metrics(y_test, y_pred)
        metrics["model"] = model_name

        results.append(metrics)

        predictions[model_name] = y_pred

    results_df = pd.DataFrame(results)

    columns = [
        "model", "accuracy", "precision", "recall",
        "f1", "TN", "FP", "FN", "TP", "cost"
    ]

    results_df = results_df[columns]

    output_dir = project_root / "results" / "metrics"
    predictions_dir = project_root / "results" / "predictions"

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        output_dir / "tuned_models_metrics.csv",
        index=False
    )

    predictions.to_csv(
        predictions_dir / "tuned_models_predictions.csv",
        index=False
    )

    print("\n3. Резултати върху тестовите данни:")
    print(results_df.to_string(index=False))

    print("\nФайловете са запазени успешно!")


if __name__ == "__main__":
    main()
