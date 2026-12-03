"""
Tree Nuts Image Classification — Model Evaluation & Visualization
-----------------------------------------------------------------
Evaluates the trained CNN (and optional MLP baseline) on the test split.

Computes and saves:
  - Test loss & test accuracy
  - Multiclass confusion matrix (raw & normalized)
  - Classification report (precision, recall, F1-score, support)
  - Per-class accuracy
  - Correctly & incorrectly classified test image examples
  - Seaborn/Matplotlib heatmaps & bar charts in `static/charts/`
  - Machine-readable results in `saved_models/evaluation_results.json`
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import datasets

from load_data import DEFAULT_DATA_DIR, get_split_paths
from model import build_model
from preprocess import IMAGE_SIZE, get_eval_transforms

BASE_DIR = Path(__file__).resolve().parent
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
CHARTS_DIR = BASE_DIR / "static" / "charts"


def evaluate_checkpoint(
    checkpoint_path: Path,
    data_dir: Path = DEFAULT_DATA_DIR,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate a saved model checkpoint on the test dataset."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    class_names: list[str] = ckpt["class_names"]
    image_size: int = int(ckpt.get("image_size", IMAGE_SIZE))

    model = build_model(model_name, num_classes=len(class_names), image_size=image_size).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    split_paths = get_split_paths(data_dir)
    test_dir = split_paths["test"]
    test_dataset = datasets.ImageFolder(root=str(test_dir), transform=get_eval_transforms(image_size))
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []
    all_confs: list[float] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)

            probs = torch.softmax(outputs, dim=1)
            confs, preds = probs.max(dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_confs.extend([round(float(c) * 100.0, 2) for c in confs.cpu()])

    n_samples = len(all_labels)
    avg_loss = round(total_loss / n_samples, 4) if n_samples else 0.0
    correct_count = sum(int(p == y) for p, y in zip(all_preds, all_labels))
    test_acc = round((correct_count / n_samples) * 100.0, 2) if n_samples else 0.0

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))
    cm_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), cm_sum, out=np.zeros_like(cm, dtype=float), where=cm_sum != 0)

    report_dict = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    per_class_accuracy = {}
    for idx, cls_name in enumerate(class_names):
        row_total = int(cm[idx].sum())
        per_class_accuracy[cls_name] = round((int(cm[idx, idx]) / row_total) * 100.0, 2) if row_total else 0.0

    # Collect correctly & incorrectly classified image examples
    correct_examples: list[dict[str, Any]] = []
    incorrect_examples: list[dict[str, Any]] = []

    for idx, (img_path_str, true_idx) in enumerate(test_dataset.samples):
        pred_idx = all_preds[idx]
        img_path = Path(img_path_str)
        try:
            rel_path = img_path.relative_to(data_dir).as_posix()
        except ValueError:
            rel_path = f"test/{class_names[true_idx]}/{img_path.name}"

        item = {
            "file_name": img_path.name,
            "image_url": f"/dataset-image/{rel_path}",
            "true_class": class_names[true_idx],
            "predicted_class": class_names[pred_idx],
            "confidence": all_confs[idx],
            "correct": bool(pred_idx == true_idx),
        }
        if pred_idx == true_idx:
            correct_examples.append(item)
        else:
            incorrect_examples.append(item)

    return {
        "model_name": model_name,
        "test_samples": n_samples,
        "correct_predictions": correct_count,
        "incorrect_predictions": n_samples - correct_count,
        "test_loss": avg_loss,
        "test_accuracy": test_acc,
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm * 100.0, 1).tolist(),
        "classification_report": report_dict,
        "per_class_accuracy": per_class_accuracy,
        "correct_examples": correct_examples[:10],
        "incorrect_examples": incorrect_examples[:10],
    }


def save_evaluation_charts(eval_results: dict[str, Any], charts_dir: Path) -> None:
    """Generate Seaborn & Matplotlib evaluation visualizations in `static/charts/`."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    models = eval_results.get("models", {})
    mlp_eval = models.get("mlp")
    if mlp_eval:
        class_names = mlp_eval["class_names"]
        cm_mlp = np.array(mlp_eval["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(9.0, 7.5))
        sns.heatmap(
            cm_mlp,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=0.5,
            linecolor="#e5e7eb",
            ax=ax,
        )
        ax.set_title("MLP Test Confusion Matrix (Counts)", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
        ax.set_ylabel("True Class", fontsize=11, fontweight="bold")
        plt.xticks(rotation=35, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(charts_dir / "confusion_matrix_mlp.png", dpi=160)
        plt.close()

    cnn_eval = models.get("cnn")
    if cnn_eval:
        class_names = cnn_eval["class_names"]
        cm = np.array(cnn_eval["confusion_matrix"])
        cm_norm = np.array(cnn_eval["confusion_matrix_normalized"]) / 100.0

        # 1. Raw Confusion Matrix Heatmap
        fig, ax = plt.subplots(figsize=(9.5, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Purples",
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=0.5,
            linecolor="#e5e7eb",
            ax=ax,
        )
        ax.set_title("CNN Test Confusion Matrix (Counts)", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
        ax.set_ylabel("True Class", fontsize=11, fontweight="bold")
        plt.xticks(rotation=35, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(charts_dir / "confusion_matrix_cnn.png", dpi=160)
        plt.close()

        # 2. Normalized Confusion Matrix Heatmap
        fig, ax = plt.subplots(figsize=(9.5, 8))
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".0%",
            cmap="BuPu",
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=0.5,
            linecolor="#e5e7eb",
            vmin=0.0,
            vmax=1.0,
            ax=ax,
        )
        ax.set_title("CNN Normalized Confusion Matrix (%)", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
        ax.set_ylabel("True Class", fontsize=11, fontweight="bold")
        plt.xticks(rotation=35, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(charts_dir / "confusion_matrix_normalized_cnn.png", dpi=160)
        plt.close()

        # 3. Per-Class Precision, Recall, F1-Score
        report = cnn_eval["classification_report"]
        precisions = [round(report[c]["precision"] * 100, 1) for c in class_names]
        recalls = [round(report[c]["recall"] * 100, 1) for c in class_names]
        f1s = [round(report[c]["f1-score"] * 100, 1) for c in class_names]

        x = np.arange(len(class_names))
        w = 0.25
        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.bar(x - w, precisions, w, label="Precision (%)", color="#6d28d9")
        ax.bar(x, recalls, w, label="Recall (%)", color="#a78bfa")
        ax.bar(x + w, f1s, w, label="F1-Score (%)", color="#38bdf8")
        ax.set_xticks(x)
        ax.set_xticklabels(class_names, rotation=30, ha="right")
        ax.set_ylim(0, 112)
        ax.set_ylabel("Score (%)")
        ax.set_title("CNN Per-Class Precision, Recall & F1-Score", fontsize=13, fontweight="bold")
        ax.legend()
        plt.tight_layout()
        plt.savefig(charts_dir / "per_class_metrics_cnn.png", dpi=160)
        plt.close()

        # 4. Per-Class Accuracy
        accs = [cnn_eval["per_class_accuracy"][c] for c in class_names]
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(class_names, accs, color="#7c3aed")
        ax.set_ylim(0, 112)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("CNN Per-Class Test Accuracy (%)", fontsize=13, fontweight="bold")
        plt.xticks(rotation=30, ha="right")
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5)
        plt.tight_layout()
        plt.savefig(charts_dir / "per_class_accuracy_cnn.png", dpi=160)
        plt.close()

    # 5. MLP vs CNN Test Comparison
    if "mlp" in models and "cnn" in models:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        names = ["MLP Baseline", "CNN Main Model"]
        accs = [models["mlp"]["test_accuracy"], models["cnn"]["test_accuracy"]]
        bars = ax.bar(names, accs, color=["#38bdf8", "#7c3aed"], width=0.45)
        ax.set_ylim(0, 110)
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title("Test Accuracy: MLP Baseline vs. CNN Main Model", fontsize=13, fontweight="bold")
        ax.bar_label(bars, fmt="%.2f%%", padding=4)
        plt.tight_layout()
        plt.savefig(charts_dir / "mlp_vs_cnn_test_comparison.png", dpi=160)
        plt.close()


def main() -> None:
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    evaluated_models: dict[str, Any] = {}
    for m_name in ("mlp", "cnn"):
        ckpt_path = SAVED_MODELS_DIR / f"best_{m_name}.pth"
        if ckpt_path.exists():
            res = evaluate_checkpoint(ckpt_path, device=device)
            evaluated_models[m_name] = res
            print(
                f"[{m_name.upper()}] Test Loss: {res['test_loss']:.4f} | "
                f"Test Accuracy: {res['test_accuracy']:.2f}% "
                f"({res['correct_predictions']}/{res['test_samples']})"
            )
        else:
            print(f"[{m_name.upper()}] Checkpoint not found at {ckpt_path}, skipping.")

    if not evaluated_models:
        raise SystemExit("No trained model checkpoints found. Run `python train.py` first.")

    output = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "models": evaluated_models,
    }
    eval_path = SAVED_MODELS_DIR / "evaluation_results.json"
    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    save_evaluation_charts(output, CHARTS_DIR)
    print(f"\nEvaluation complete! Results saved to {eval_path}")
    print(f"Charts saved to {CHARTS_DIR}")


if __name__ == "__main__":
    main()

