
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def load_data():
    """Зарежда оригиналния German Credit Dataset."""
    project_root = Path(__file__).resolve().parents[1]
    file_path = project_root / "data" / "raw" / "german_credit.csv"
    return pd.read_csv(file_path)


def prepare_data(data):
    """Разделя характеристиките от целевата променлива."""
    X = data.drop(columns=["target", "sample_id"]).copy()

    # Original: 1 = good, 2 = bad
    # New: 0 = good, 1 = bad
    y = (data["target"] == 2).astype(int)

    return X, y


def split_data(X, y, sample_ids):
    """Разделя данните и запазва идентификаторите."""

    return train_test_split(
        X,
        y,
        sample_ids,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


def create_preprocessor(X_train):
    """Създава трансформации за числови и категорийни характеристики."""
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


def main():
    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("1. Зареждане на данните...")
    data = load_data()

    # Уникален идентификатор за всеки запис
    data.insert(0, "sample_id", range(1, len(data) + 1))

    print("2. Подготовка на характеристиките...")
    X, y = prepare_data(data)

    sample_ids = data["sample_id"]

    print("\nРазпределение на target:")
    print(y.value_counts().sort_index())

    print("\n3. Разделяне на training и testing...")
    X_train, X_test, y_train, y_test, train_ids, test_ids = split_data(
    X, y, sample_ids
    )

    print(f"\nTraining records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    train_data = X_train.copy()
    train_data.insert(0, "sample_id", train_ids)
    train_data["target"] = y_train

    test_data = X_test.copy()
    test_data.insert(0, "sample_id", test_ids)
    test_data["target"] = y_test

    test_features = X_test.copy()
    test_features.insert(0, "sample_id", test_ids)

    print("\n4. Запазване на CSV файловете...")

    train_data.to_csv(
        output_dir / "train.csv",
        index=False
    )

    test_data.to_csv(
        output_dir / "test.csv",
        index=False
    )

    test_features.to_csv(
        output_dir / "test_features.csv",
        index=False
    )

    print("\n5. Създаване и проверка на preprocessing pipeline...")

    preprocessor = create_preprocessor(X_train)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print(f"\nОбработени training данни: {X_train_processed.shape}")
    print(f"Обработени testing данни: {X_test_processed.shape}")

    print("\n6. Проверка на записаните файлове...")

    for filename in ["train.csv", "test.csv", "test_features.csv"]:
        file_path = output_dir / filename
        saved_data = pd.read_csv(file_path)

        print(
            f"{filename}: "
            f"{saved_data.shape[0]} реда, "
            f"{saved_data.shape[1]} колони"
        )

    print("\nВсички файлове са създадени успешно!")
    print(f"Местоположение: {output_dir}")


if __name__ == "__main__":
    main()
