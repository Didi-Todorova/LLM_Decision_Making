
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(y_true, y_pred, model_name, output_dir):
    """Създава и запазва Confusion Matrix."""

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Good (0)", "Bad (1)"],
        yticklabels=["Good (0)", "Bad (1)"]
    )

    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")
    plt.savefig(
        output_dir / f"confusion_matrix_{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_metrics_comparison(metrics, output_dir):
    """Сравнява основните метрики на двата модела."""

    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1"
    ]

    metrics_to_plot = metrics.set_index("model")[metric_columns]

    ax = metrics_to_plot.plot(
        kind="bar",
        figsize=(10, 6),
        width=0.75
    )

    ax.set_title("Comparison of ML Model Performance")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=0
    )

    ax.legend(
        ["Accuracy", "Precision", "Recall", "F1-score"],
        loc="lower right"
    )

    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        output_dir / "metrics_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_cost_comparison(metrics, output_dir):
    """Сравнява German Credit Cost на моделите."""

    plt.figure(figsize=(8, 5))

    ax = sns.barplot(
        data=metrics,
        x="model",
        y="german_credit_cost"
    )

    ax.set_title("German Credit Cost Comparison")
    ax.set_xlabel("Model")
    ax.set_ylabel("Total Cost")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=3)

    plt.tight_layout()

    plt.savefig(
        output_dir / "cost_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def main():
    project_root = Path(__file__).resolve().parents[1]

    metrics_dir = project_root / "results" / "metrics"
    predictions_dir = project_root / "results" / "predictions"
    figures_dir = project_root / "results" / "figures"

    figures_dir.mkdir(parents=True, exist_ok=True)

    print("Зареждане на резултатите...")

    metrics = pd.read_csv(
        metrics_dir / "baseline_metrics.csv"
    )

    predictions = pd.read_csv(
        predictions_dir / "baseline_predictions.csv"
    )

    y_true = predictions["actual"]

    print("\nСъздаване на Confusion Matrix за Logistic Regression...")

    plot_confusion_matrix(
        y_true,
        predictions["logistic_regression"],
        "Logistic Regression",
        figures_dir
    )

    print("Създаване на Confusion Matrix за Random Forest...")

    plot_confusion_matrix(
        y_true,
        predictions["random_forest"],
        "Random Forest",
        figures_dir
    )

    print("Създаване на сравнителна графика на метриките...")

    plot_metrics_comparison(
        metrics,
        figures_dir
    )

    print("Създаване на графика за German Credit Cost...")

    plot_cost_comparison(
        metrics,
        figures_dir
    )

    print("\nВсички графики са създадени успешно!")

    print(f"Местоположение: {figures_dir}")

    print("\nСъздадени файлове:")

    for file_path in sorted(figures_dir.glob("*.png")):
        print(file_path.name)


if __name__ == "__main__":
    main()
