
from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo


def load_data():
    """Изтегля German Credit Dataset от UCI."""
    dataset = fetch_ucirepo(id=144)

    X = dataset.data.features
    y = dataset.data.targets

    data = X.copy()
    data["target"] = y.iloc[:, 0]

    return data


def main():
    # Определяме основната папка на проекта
    project_root = Path(__file__).resolve().parents[1]

    # Папка за оригиналните данни
    output_dir = project_root / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Изтегляме данните
    print("Изтегляне на German Credit Dataset...")
    data = load_data()

    # Запазваме данните в CSV файл
    output_file = output_dir / "german_credit.csv"
    data.to_csv(output_file, index=False)

    # Показваме основна информация
    print("\nДанните са изтеглени успешно!")
    print(f"Размер на набора: {data.shape}")
    print(f"\nПървите 5 записа:\n{data.head()}")
    print(f"\nТипове на колоните:\n{data.dtypes}")
    print(f"\nЛипсващи стойности:\n{data.isnull().sum()}")
    print(f"\nРазпределение на целевата променлива:\n{data['target'].value_counts()}")
    print(f"\nФайлът е запазен в: {output_file}")


if __name__ == "__main__":
    main()
