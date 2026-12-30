
from pathlib import Path
import pandas as pd


def load_baseline_predictions():
    """Зарежда предсказанията на класическите модели."""

    project_root = Path(__file__).resolve().parents[1]
    file_path = project_root / "results" / "predictions" / "baseline_predictions.csv"

    return pd.read_csv(file_path)


def standardize_predictions(predictions):
    """Преобразува резултатите в общ формат."""

    results = []

    model_columns = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest"
    }

    for model_column, model_name in model_columns.items():

        model_results = pd.DataFrame({
            "sample_id": predictions["sample_id"],
            "actual": predictions["actual"],
            "predicted": predictions[model_column],
            "model": model_name
        })

        results.append(model_results)

    standardized = pd.concat(results, ignore_index=True)

    return standardized


def validate_predictions(data):
    print("\n3. Проверка на общия формат...")

    assert data["sample_id"].notna().all()
    assert data["actual"].notna().all()
    assert data["predicted"].notna().all()
    assert data["model"].notna().all()

    assert set(data["actual"].unique()).issubset({0, 1})
    assert set(data["predicted"].unique()).issubset({0, 1})

    counts = data.groupby("model")["sample_id"].nunique()

    assert (counts == 200).all()

    actual_counts = data.groupby("sample_id")["actual"].nunique()

    assert (actual_counts == 1).all()

    print("Всички проверки преминаха успешно!")
    print("\nБрой предсказания по модели:")
    print(counts)


def main():
    print("1. Зареждане на предсказанията...")

    predictions = load_baseline_predictions()

    print("2. Преобразуване в общ формат...")

    standardized = standardize_predictions(predictions)

    validate_predictions(standardized)

    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "results" / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "standardized_predictions.csv"

    standardized.to_csv(output_file, index=False)

    print("\nПреобразуването е успешно!")
    print(f"Общ брой предсказания: {len(standardized)}")
    print(f"\nПървите 10 реда:\n{standardized.head(10)}")
    print(f"\nФайлът е запазен в: {output_file}")


if __name__ == "__main__":
    main()
