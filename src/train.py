"""Model training, evaluation, and confusion matrix generation."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.dataset import DEFAULT_DATASET_PATH, load_dataset
from src.features import build_feature_union

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "phishing_detector.joblib"
DEFAULT_CM_PATH = PROJECT_ROOT / "outputs" / "confusion_matrix.png"
LABELS = ["Safe", "Phishing"]


def plot_confusion_matrix(cm, output_path: Path = DEFAULT_CM_PATH) -> Path:
    """Save a labeled confusion matrix heatmap PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title("Phishing Email Detection - Confusion Matrix", fontsize=13, pad=12)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def train_and_evaluate(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    cm_path: Path = DEFAULT_CM_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, object]:
    """Train candidate Scikit-learn models, select the best, and save artifacts."""
    df = load_dataset(dataset_path)
    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=random_state),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200, random_state=random_state
        ),
    }

    best_name = ""
    best_pipeline: Pipeline | None = None
    best_acc = -1.0
    best_f1 = -1.0
    best_preds = None
    results: list[dict[str, float | str]] = []

    for name, clf in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("features", build_feature_union()),
                ("classifier", clf),
            ]
        )
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, pos_label="Phishing")
        results.append({"model": name, "accuracy": acc, "f1_phishing": f1})

        if (acc, f1) > (best_acc, best_f1):
            best_name = name
            best_pipeline = pipeline
            best_acc = acc
            best_f1 = f1
            best_preds = preds

    assert best_pipeline is not None and best_preds is not None

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)

    cm = confusion_matrix(y_test, best_preds, labels=LABELS)
    saved_cm_path = plot_confusion_matrix(cm, cm_path)
    report = classification_report(y_test, best_preds, labels=LABELS, digits=4)

    print("=== Model Comparison ===")
    print(pd.DataFrame(results).to_string(index=False))
    print(f"\nSelected Best Model: {best_name}")
    print(f"Test Accuracy: {best_acc:.4%}")
    print("\nConfusion Matrix (rows=True [Safe, Phishing], cols=Pred [Safe, Phishing]):")
    print(cm)
    print("\nClassification Report:")
    print(report)
    print(f"Saved trained model to: {model_path}")
    print(f"Saved confusion matrix plot to: {saved_cm_path}")

    return {
        "best_model_name": best_name,
        "accuracy": best_acc,
        "f1_phishing": best_f1,
        "confusion_matrix": cm,
        "classification_report": report,
        "model_path": model_path,
        "cm_path": saved_cm_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Phishing Email Detection Model.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Path to CSV dataset.")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH, help="Output model path.")
    parser.add_argument("--cm-out", type=Path, default=DEFAULT_CM_PATH, help="Output confusion matrix PNG.")
    args = parser.parse_args()

    train_and_evaluate(
        dataset_path=args.dataset,
        model_path=args.model_out,
        cm_path=args.cm_out,
    )


if __name__ == "__main__":
    main()
