
from pathlib import Path
import pandas as pd


def main():
    project_root = Path(__file__).resolve().parents[1]

    predictions_dir = project_root / "results" / "predictions"

    baseline = pd.read_csv(
        predictions_dir / "baseline_predictions.csv"
    )

    tuned = pd.read_csv(
        predictions_dir / "tuned_models_predictions.csv"
    )

    # Проверка дали двата файла съдържат едни и същи записи
    assert set(baseline["sample_id"]) == set(tuned["sample_id"])
    assert baseline["sample_id"].is_unique
    assert tuned["sample_id"].is_unique

    baseline = baseline.sort_values("sample_id").reset_index(drop=True)
    tuned = tuned.sort_values("sample_id").reset_index(drop=True)

    assert (baseline["sample_id"] == tuned["sample_id"]).all()
    assert (baseline["actual"] == tuned["actual"]).all()

    # Преобразуване в общ формат
    model_columns = {
        "logistic_regression": "Logistic Regression (baseline)",
        "random_forest": "Random Forest (baseline)",
        "Logistic Regression (tuned)": "Logistic Regression (tuned)",
        "Random Forest (tuned)": "Random Forest (tuned)"
    }

    results = []

    for column, model_name in model_columns.items():

        source = baseline if column in [
            "logistic_regression",
            "random_forest"
        ] else tuned

        model_results = pd.DataFrame({
            "sample_id": source["sample_id"],
            "actual": source["actual"],
            "predicted": source[column],
            "model": model_name
        })

        results.append(model_results)

    combined = pd.concat(results, ignore_index=True)

    # Проверки
    assert len(combined) == 800
    assert combined.groupby("model")["sample_id"].nunique().eq(200).all()
    assert combined[["actual", "predicted"]].notna().all().all()

    output_file = (
        predictions_dir / "standardized_predictions_all_models.csv"
    )

    combined.to_csv(output_file, index=False)

    print("Обединяването приключи успешно!")
    print(f"\nОбщ брой предсказания: {len(combined)}")
    print("\nБрой предсказания по модели:")
    print(combined.groupby("model")["sample_id"].nunique())
    print(f"\nФайлът е запазен в: {output_file}")


if __name__ == "__main__":
    main()
