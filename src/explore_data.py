
from pathlib import Path
import pandas as pd


def main():
    # Намираме основната директория на проекта
    project_root = Path(__file__).resolve().parents[1]

    # Зареждаме оригиналния CSV файл
    file_path = project_root / "data" / "raw" / "german_credit.csv"
    data = pd.read_csv(file_path)

    print("=" * 60)
    print("1. ОБЩА ИНФОРМАЦИЯ")
    print("=" * 60)

    print(f"Брой записи: {data.shape[0]}")
    print(f"Брой колони: {data.shape[1]}")

    print("\nИмена на колоните:")
    print(data.columns.tolist())

    print("\n" + "=" * 60)
    print("2. СТАТИСТИКА НА ЧИСЛОВИТЕ ХАРАКТЕРИСТИКИ")
    print("=" * 60)

    print(data.describe())

    print("\n" + "=" * 60)
    print("3. РАЗПРЕДЕЛЕНИЕ НА КАТЕГОРИЙНИТЕ ХАРАКТЕРИСТИКИ")
    print("=" * 60)

    categorical_columns = data.select_dtypes(
        include=["object", "str"]
    ).columns

    for column in categorical_columns:
        print(f"\n{column}:")
        print(data[column].value_counts())

    print("\n" + "=" * 60)
    print("4. РАЗПРЕДЕЛЕНИЕ НА TARGET")
    print("=" * 60)

    print(data["target"].value_counts())
    print("\nПроцентно разпределение:")
    print(data["target"].value_counts(normalize=True) * 100)

    print("\n" + "=" * 60)
    print("5. ПРОВЕРКА ЗА ДУБЛИРАНИ РЕДОВЕ")
    print("=" * 60)

    print(f"Дублирани редове: {data.duplicated().sum()}")


    # Запазване на обобщението от EDA
    summary_dir = project_root / "results" / "metrics"
    summary_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame({
        "Metric": [
            "Number of records",
            "Number of features",
            "Missing values",
            "Duplicate rows",
            "Good credit risk",
            "Bad credit risk"
        ],
        "Value": [
            len(data),
            len(data.columns) - 1,
            data.isnull().sum().sum(),
            data.duplicated().sum(),
            (data["target"] == 1).sum(),
            (data["target"] == 2).sum()
        ]
    })

    summary.to_csv(
        summary_dir / "eda_summary.csv",
        index=False
    )

if __name__ == "__main__":
    main()
