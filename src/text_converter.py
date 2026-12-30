
from pathlib import Path
import pandas as pd


# Превод на категорийни кодове към разбираеми описания
CATEGORY_MAPPINGS = {
    "Attribute1": {
        "A11": "Checking account balance below 0 DM",
        "A12": "Checking account balance between 0 and 200 DM",
        "A13": "Checking account balance of at least 200 DM or salary assignment for at least one year",
        "A14": "No checking account"
    },
    "Attribute3": {
        "A30": "No previous credits or all previous credits paid back duly",
        "A31": "All credits at this bank paid back duly",
        "A32": "Existing credits paid back duly",
        "A33": "Previous delays in repayment",
        "A34": "Critical account or other credits at another bank"
    },
    "Attribute4": {
        "A40": "New car",
        "A41": "Used car",
        "A42": "Furniture or equipment",
        "A43": "Radio or television",
        "A44": "Domestic appliances",
        "A45": "Repairs",
        "A46": "Education",
        "A47": "Vacation",
        "A48": "Retraining",
        "A49": "Business",
        "A410": "Other purpose"
    },
    "Attribute6": {
        "A61": "Savings below 100 DM",
        "A62": "Savings between 100 and 500 DM",
        "A63": "Savings between 500 and 1000 DM",
        "A64": "Savings of at least 1000 DM",
        "A65": "Unknown savings or no savings account"
    },
    "Attribute7": {
        "A71": "Unemployed",
        "A72": "Employed for less than one year",
        "A73": "Employed between one and four years",
        "A74": "Employed between four and seven years",
        "A75": "Employed for at least seven years"
    },
    "Attribute9": {
        "A91": "Male, divorced or separated",
        "A92": "Female, divorced, separated or married",
        "A93": "Male, single",
        "A94": "Male, married or widowed",
        "A95": "Female, single"
    },
    "Attribute10": {
        "A101": "No other debtors or guarantors",
        "A102": "Co-applicant",
        "A103": "Guarantor"
    },
    "Attribute12": {
        "A121": "Real estate",
        "A122": "Building society savings agreement or life insurance, if no real estate",
        "A123": "Car or other property not included in savings accounts, if neither real estate nor A122 applies",
        "A124": "Unknown property or no property"
    },
    "Attribute14": {
        "A141": "Other installment plan with a bank",
        "A142": "Other installment plan with a store",
        "A143": "No other installment plans"
    },
    "Attribute15": {
        "A151": "Rents housing",
        "A152": "Owns housing",
        "A153": "Lives in housing free of charge"
    },
    "Attribute17": {
        "A171": "Unemployed or unskilled non-resident",
        "A172": "Unskilled resident worker",
        "A173": "Skilled employee or official",
        "A174": "Management, self-employed, highly qualified employee or officer"
    },
    "Attribute19": {
        "A191": "No telephone registered",
        "A192": "Telephone registered in applicant's name"
    },
    "Attribute20": {
        "A201": "Foreign worker: yes",
        "A202": "Foreign worker: no"
    }
}


# Описателни имена на числовите характеристики
NUMERIC_FEATURES = {
    "Attribute2": ("Credit duration", "months"),
    "Attribute5": ("Credit amount", "DM"),
    "Attribute8": ("Installment rate", "% of disposable income"),
    "Attribute11": ("Duration at current residence", "years"),
    "Attribute13": ("Age", "years"),
    "Attribute16": ("Number of existing credits at this bank", ""),
    "Attribute18": ("Number of people the applicant is liable to support", "")
}


def convert_record_to_text(record):
    """Преобразува един кандидат в текстово описание."""

    lines = ["Credit applicant profile:"]

    # Категорийни характеристики
    for attribute, mapping in CATEGORY_MAPPINGS.items():
        value = str(record[attribute])
        description = mapping.get(value, f"Unknown category ({value})")
        lines.append(f"- {attribute}: {description}")

    # Числови характеристики
    for attribute, (name, unit) in NUMERIC_FEATURES.items():
        value = record[attribute]

        if unit:
            lines.append(f"- {name}: {value} {unit}")
        else:
            lines.append(f"- {name}: {value}")

    return "\n".join(lines)

def validate_text_files(train_output, test_output):
    print("\nПроверка на текстовите файлове...")

    assert len(train_output) == 800
    assert len(test_output) == 200

    assert train_output["sample_id"].is_unique
    assert test_output["sample_id"].is_unique

    assert train_output["profile_text"].notna().all()
    assert test_output["profile_text"].notna().all()

    assert set(train_output["sample_id"]).isdisjoint(
        set(test_output["sample_id"])
    )

    assert set(train_output["target_label"].unique()) == {"good", "bad"}

    print("Всички проверки преминаха успешно!")

def main():
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data" / "processed"
    output_dir = project_root / "data" / "processed"

    print("Зареждане на тренировъчните и тестовите данни...")

    train_data = pd.read_csv(data_dir / "train.csv")
    test_data = pd.read_csv(data_dir / "test_features.csv")

    print("Преобразуване на тренировъчните записи...")

    train_output = pd.DataFrame({
        "sample_id": train_data["sample_id"],
        "profile_text": train_data.apply(
            convert_record_to_text, axis=1
        ),
        "target": train_data["target"],
        "target_label": train_data["target"].map({
            0: "good",
            1: "bad"
        })
    })


    print("Преобразуване на тестовите записи...")

    test_output = pd.DataFrame({
        "sample_id": test_data["sample_id"],
        "profile_text": test_data.apply(
            convert_record_to_text, axis=1
        )
    })

    validate_text_files(train_output, test_output)

    train_output.to_csv(
        output_dir / "train_text.csv",
        index=False
    )

    test_output.to_csv(
        output_dir / "test_text.csv",
        index=False
    )

    print("\nТекстовите описания са създадени успешно!")

    print(f"Training записи: {len(train_output)}")
    print(f"Testing записи: {len(test_output)}")

    print("\nПример за текстово описание:")
    print(train_output.iloc[0]["profile_text"])

    print("\nСъздадени файлове:")
    print(output_dir / "train_text.csv")
    print(output_dir / "test_text.csv")


if __name__ == "__main__":
    main()
