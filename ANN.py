"""
Tree Nuts Image Classification — Artificial Neural Network (ANN)
----------------------------------------------------------------
Standalone PyTorch ANN module for 10-class Tree Nuts Image Classification.

Features:
  - Extracts resized (64x64) normalized RGB features and feeds them through a
    multi-layer Artificial Neural Network with BatchNorm1d, ReLU, and Dropout.
  - Trains, validates, and tests on `Tree Nuts Image Classification/`.
  - Generates confusion matrix & classification report (precision, recall, F1).
  - Saves `saved_models/best_ann.pth`, `saved_models/ann_results.json`,
    and Matplotlib/Seaborn charts in `static/charts/`.
  - Supports single-image prediction for the Flask web dashboard.
"""

from __future__ import annotations

import argparse
import json
import random
import time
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
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from load_data import DEFAULT_DATA_DIR, get_split_paths

BASE_DIR = Path(__file__).resolve().parent
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
CHARTS_DIR = BASE_DIR / "static" / "charts"

ANN_IMAGE_SIZE = 64
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)


class TreeNutANN(nn.Module):
    """
    Artificial Neural Network (ANN) with Batch Normalization & Dropout.
    Input: (B, 3, 64, 64) -> Flattened (B, 12288)
      -> Linear(12288, 512) -> BatchNorm1d -> ReLU -> Dropout(0.35)
      -> Linear(512, 256)   -> BatchNorm1d -> ReLU -> Dropout(0.30)
      -> Linear(256, 128)   -> BatchNorm1d -> ReLU -> Dropout(0.20)
      -> Linear(128, 10)
    """

    def __init__(self, num_classes: int = 10, image_size: int = ANN_IMAGE_SIZE) -> None:
        super().__init__()
        in_features = 3 * image_size * image_size
        self.flatten = nn.Flatten()
        self.network = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(self.flatten(x))


def get_ann_transforms(train: bool = False, image_size: int = ANN_IMAGE_SIZE) -> transforms.Compose:
    ops: list[Any] = [
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.Resize((image_size, image_size)),
    ]
    if train:
        ops.extend([transforms.RandomHorizontalFlip(0.5), transforms.RandomRotation(10)])
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)])
    return transforms.Compose(ops)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if is_train:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if is_train:
                loss.backward()
                optimizer.step()

            bs = labels.size(0)
            total_loss += loss.item() * bs
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += bs

    return round(total_loss / total, 4), round((correct / total) * 100.0, 2)


def train_and_evaluate_ann(
    data_dir: Path = DEFAULT_DATA_DIR,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 0.001,
    seed: int = 42,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_paths = get_split_paths(data_dir)

    train_ds = datasets.ImageFolder(str(split_paths["train"]), transform=get_ann_transforms(train=True))
    valid_ds = datasets.ImageFolder(str(split_paths["valid"]), transform=get_ann_transforms(train=False))
    test_ds = datasets.ImageFolder(str(split_paths["test"]), transform=get_ann_transforms(train=False))

    class_names = train_ds.classes
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = TreeNutANN(num_classes=len(class_names), image_size=ANN_IMAGE_SIZE).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "valid_loss": [], "train_acc": [], "valid_acc": []}
    best_val_acc, best_val_loss, best_epoch = -1.0, float("inf"), 0
    ckpt_path = SAVED_MODELS_DIR / "best_ann.pth"

    print(f"\nTraining TreeNutANN | Params: {param_count:,} | Device: {device}")
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = _run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = _run_epoch(model, valid_loader, criterion, device, None)
        history["train_loss"].append(tr_loss)
        history["valid_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["valid_acc"].append(va_acc)

        is_best = (va_acc > best_val_acc) or (va_acc == best_val_acc and va_loss < best_val_loss)
        if is_best:
            best_val_acc, best_val_loss, best_epoch = va_acc, va_loss, epoch
            torch.save(
                {
                    "model_name": "ann",
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "image_size": ANN_IMAGE_SIZE,
                    "best_val_acc": best_val_acc,
                    "best_epoch": best_epoch,
                },
                ckpt_path,
            )
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Acc: {tr_acc:6.2f}% | Val Acc: {va_acc:6.2f}%")

    duration_sec = round(time.time() - start_time, 2)

    # Evaluate best checkpoint on test set
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_preds, all_labels = [], []
    test_loss_sum = 0.0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            test_loss_sum += criterion(outputs, labels).item() * labels.size(0)
            all_preds.extend(outputs.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    test_samples = len(all_labels)
    test_loss = round(test_loss_sum / test_samples, 4)
    correct_preds = sum(int(p == y) for p, y in zip(all_preds, all_labels))
    test_acc = round((correct_preds / test_samples) * 100.0, 2)

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))
    report = classification_report(
        all_labels, all_preds, target_names=class_names, output_dict=True, zero_division=0
    )

    # Save charts
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title("ANN Test Confusion Matrix", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "ann_confusion_matrix.png", dpi=150)
    plt.close()

    results = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": "ann",
        "architecture": "3-Hidden-Layer ANN (12288 -> 512 -> 256 -> 128 -> 10, BatchNorm + Dropout)",
        "parameters": {"total": param_count},
        "config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "image_size": ANN_IMAGE_SIZE,
            "optimizer": "Adam",
            "loss_function": "CrossEntropyLoss",
            "seed": seed,
        },
        "class_names": class_names,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "final_train_acc": history["train_acc"][-1],
        "duration_seconds": duration_sec,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "correct_predictions": correct_preds,
        "test_samples": test_samples,
        "history": history,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }

    with (SAVED_MODELS_DIR / "ann_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"[ANN] Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.2f}% ({correct_preds}/{test_samples})")
    return results


def predict_ann_image(image: Image.Image) -> dict[str, Any]:
    """Predict the tree nut class of a PIL Image using the saved ANN checkpoint."""
    ckpt_path = SAVED_MODELS_DIR / "best_ann.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError("ANN checkpoint not found. Run `python ANN.py` first.")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names: list[str] = ckpt["class_names"]
    image_size = int(ckpt.get("image_size", ANN_IMAGE_SIZE))

    model = TreeNutANN(num_classes=len(class_names), image_size=image_size)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tensor = get_ann_transforms(train=False, image_size=image_size)(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0).tolist()

    scored = sorted(
        [{"class_name": c, "probability": round(float(p) * 100.0, 2)} for c, p in zip(class_names, probs)],
        key=lambda x: x["probability"],
        reverse=True,
    )
    return {
        "model_used": "ANN",
        "predicted_class": scored[0]["class_name"],
        "confidence": scored[0]["probability"],
        "probabilities": scored,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate TreeNutANN.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    train_and_evaluate_ann(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
