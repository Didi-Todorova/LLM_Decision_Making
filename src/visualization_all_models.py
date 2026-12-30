from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def main():
    project_root = Path(__file__).resolve().parents[1]

    metrics_file = (
        project_root / "results" / "metrics" / "all_models_comparison.csv"
    )
    predictions_file = (
        project_root / "results" / "predictions"
        / "standardized_predictions_all_models.csv"
    )

    output_dir = project_root / "results" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(metrics_file)
    predictions = pd.read_csv(predictions_file)

    sns.set_theme(style="whitegrid")

    # 1. Сравнение на основните метрики
    metric_columns = ["accuracy", "precision", "recall", "f1"]

    metrics_long = metrics.melt(
        id_vars="model",
        value_vars=metric_columns,
        var_name="Metric",
        value_name="Score"
    )

    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=metrics_long,
        x="model",
        y="Score",
        hue="Metric"
    )
    plt.title("Comparison of ML Models")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "all_models_metrics.png", dpi=300)
    plt.close()

    # 2. Сравнение на цената на грешките
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=metrics,
        x="model",
        y="cost"
    )
    plt.title("Weighted Error Cost Comparison")
    plt.xlabel("Model")
    plt.ylabel("Total Cost")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "all_models_cost.png", dpi=300)
    plt.close()

    # 3. Confusion matrix за всеки модел
    for model_name in metrics["model"]:
        model_data = predictions[
            predictions["model"] == model_name
        ]

        cm = confusion_matrix(
            model_data["actual"],
            model_data["predicted"],
            labels=[0, 1]
        )

        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Good", "Bad"],
            yticklabels=["Good", "Bad"]
        )
        plt.title(f"Confusion Matrix - {model_name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()

        safe_name = model_name.lower().replace(" ", "_")
        plt.savefig(
            output_dir / f"confusion_matrix_{safe_name}.png",
            dpi=300
        )
        plt.close()

    print("Визуализациите са създадени успешно!")
    print(f"Местоположение: {output_dir}")


if __name__ == "__main__":
    main()