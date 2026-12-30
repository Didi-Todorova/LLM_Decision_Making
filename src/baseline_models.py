
from pathlib import Path
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def create_preprocessor(X_train):
    """Създава preprocessing трансформации."""

    numerical_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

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

    return preprocessor


def train_models(X_train, y_train):
    """Обучава Logistic Regression и Random Forest."""

    preprocessor_lr = create_preprocessor(X_train)

    logistic_regression = Pipeline(
        steps=[
            ("preprocessor", preprocessor_lr),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42
                )
            )
        ]
    )

    preprocessor_rf = create_preprocessor(X_train)

    random_forest = Pipeline(
        steps=[
            ("preprocessor", preprocessor_rf),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=None,
                    random_state=42,
                    class_weight=None
                )
            )
        ]
    )

    print("\nОбучение на Logistic Regression...")
    logistic_regression.fit(X_train, y_train)
    print("Logistic Regression е обучен успешно!")

    print("\nОбучение на Random Forest...")
    random_forest.fit(X_train, y_train)
    print("Random Forest е обучен успешно!")

    return logistic_regression, random_forest


def main():
    project_root = Path(__file__).resolve().parents[1]

    data_dir = project_root / "data" / "processed"
    models_dir = project_root / "results" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Зареждане на training данните...")

    train_data = __import__("pandas").read_csv(
        data_dir / "train.csv"
    )

    X_train = train_data.drop(columns=["target", "sample_id"])
    y_train = train_data["target"]

    print(f"Training records: {len(X_train)}")
    print(f"Брой характеристики: {X_train.shape[1]}")

    logistic_regression, random_forest = train_models(
        X_train,
        y_train
    )

    print("\nЗапазване на обучените модели...")

    joblib.dump(
        logistic_regression,
        models_dir / "logistic_regression.joblib"
    )

    joblib.dump(
        random_forest,
        models_dir / "random_forest.joblib"
    )

    print("\nМоделите са запазени успешно!")
    print(f"Местоположение: {models_dir}")


if __name__ == "__main__":
    main()
