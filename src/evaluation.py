
from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def calculate_german_credit_cost(y_true, y_pred):
    """
    German Credit cost matrix:
    FP = 1
    FN = 5

    Positive class (1) = bad credit.
    """

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    total_cost = fp * 1 + fn * 5

    return total_cost, tn, fp, fn, tp


def evaluate_model(model, X_test, y_test, model_name):
    """Оценява модел и връща метриките."""

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    cost, tn, fp, fn, tp = calculate_german_credit_cost(
        y_test, y_pred
    )

    print(f"\n{'=' * 50}")
    print(f"РЕЗУЛТАТИ: {model_name}")
    print(f"{'=' * 50}")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print(f"\nConfusion Matrix:")
    print(f"TN: {tn}, FP: {fp}")
    print(f"FN: {fn}, TP: {tp}")

    print(f"\nGerman Credit Cost: {cost}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["good", "bad"],
        zero_division=0
    ))

    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "german_credit_cost": cost
    }, y_pred


def main():
    project_root = Path(__file__).resolve().parents[1]

    data_dir = project_root / "data" / "processed"
    models_dir = project_root / "results" / "models"
    metrics_dir = project_root / "results" / "metrics"
    predictions_dir = project_root / "results" / "predictions"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    print("Зареждане на тестовите данни...")

    test_data = pd.read_csv(data_dir / "test.csv")

    X_test = test_data.drop(columns=["target", "sample_id"])
    y_test = test_data["target"]

    sample_ids = test_data["sample_id"]

    print(f"Testing records: {len(X_test)}")

    print("\nЗареждане на обучените модели...")

    logistic_regression = joblib.load(
        models_dir / "logistic_regression.joblib"
    )

    random_forest = joblib.load(
        models_dir / "random_forest.joblib"
    )

    print("Моделите са заредени успешно!")

    results = []
    predictions = pd.DataFrame({
        "sample_id": sample_ids,
        "actual": y_test
    })

    print("\nОценяване на Logistic Regression...")

    lr_metrics, lr_predictions = evaluate_model(
        logistic_regression,
        X_test,
        y_test,
        "Logistic Regression"
    )

    results.append(lr_metrics)
    predictions["logistic_regression"] = lr_predictions

    print("\nОценяване на Random Forest...")

    rf_metrics, rf_predictions = evaluate_model(
        random_forest,
        X_test,
        y_test,
        "Random Forest"
    )

    results.append(rf_metrics)
    predictions["random_forest"] = rf_predictions

    print("\nЗапазване на резултатите...")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        metrics_dir / "baseline_metrics.csv",
        index=False
    )

    predictions.to_csv(
        predictions_dir / "baseline_predictions.csv",
        index=False
    )

    print("\nСравнение на моделите:")
    print(results_df.to_string(index=False))

    print("\nРезултатите са запазени успешно!")


if __name__ == "__main__":
    main()
