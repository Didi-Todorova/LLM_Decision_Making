
from pathlib import Path
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import confusion_matrix, make_scorer


# 1. Изчисляване на цената на грешките
def calculate_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return fp * 1 + fn * 5


# 2. Зареждане на тренировъчните данни
def load_training_data():
    project_root = Path(__file__).resolve().parents[1]

    file_path = (
        project_root / "data" / "processed" / "train.csv"
    )

    data = pd.read_csv(file_path)

    X = data.drop(columns=["target", "sample_id"])
    y = data["target"]

    return X, y


def main():
    project_root = Path(__file__).resolve().parents[1]

    print("1. Зареждане на тренировъчните данни...")

    X_train, y_train = load_training_data()

    # 3. Разделяне на характеристиките
    numerical_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    # 4. Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_columns),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns
            )
        ]
    )

    # 5. Random Forest Pipeline
    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    random_state=42,
                    n_jobs=1
                )
            )
        ]
    )

    # 6. Параметри за настройване
    parameter_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [5, 10, None],
        "model__min_samples_split": [2, 10],
        "model__class_weight": [None, "balanced"]
    }

    # 7. Stratified 5-fold Cross-validation
    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # 8. Scorer за цената на грешките
    cost_scorer = make_scorer(
        calculate_cost,
        greater_is_better=False
    )

    # 9. Grid Search
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring=cost_scorer,
        cv=cross_validation,
        n_jobs=-1,
        return_train_score=True
    )

    print("2. Стартиране на GridSearchCV...")
    print("Ще бъдат проверени 24 конфигурации с 5-fold CV.")
    print("Общо обучения: 120")

    grid_search.fit(X_train, y_train)

    # 10. Резултати
    print("\n3. Резултати от настройването:")

    best_cost = -grid_search.best_score_

    print("\nНай-добри параметри:")
    print(grid_search.best_params_)

    print(
        f"\nСредна цена на грешките при CV: "
        f"{best_cost:.2f}"
    )

    # 11. Запазване на резултатите
    results = pd.DataFrame(grid_search.cv_results_)

    results["mean_validation_cost"] = (
        -results["mean_test_score"]
    )

    results["std_validation_cost"] = (
        results["std_test_score"]
    )

    results = results.sort_values(
        "mean_validation_cost"
    )

    metrics_dir = project_root / "results" / "metrics"
    models_dir = project_root / "results" / "models"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        metrics_dir / "random_forest_tuning_results.csv",
        index=False
    )

    # 12. Запазване на най-добрия модел
    model_file = (
        models_dir / "random_forest_tuned.joblib"
    )

    joblib.dump(grid_search.best_estimator_, model_file)

    print("\nНастройването приключи успешно!")
    print(f"Резултати: {metrics_dir}")
    print(f"Най-добър модел: {model_file}")


if __name__ == "__main__":
    main()
