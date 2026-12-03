"""
Tree Nuts Image Classification — Training Pipeline
--------------------------------------------------
Trains both the baseline MLP (`TreeNutMLP`) and main CNN (`TreeNutCNN`)
using PyTorch, CrossEntropyLoss, and the Adam optimizer.

Saves:
  - Best model weights to `saved_models/best_cnn.pth` and `saved_models/best_mlp.pth`
  - Epoch-wise metrics to `saved_models/training_history.json`
  - Training history & comparison charts to `static/charts/`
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
import torch
import torch.nn as nn
from torch.optim import Adam

from load_data import DEFAULT_DATA_DIR
from model import build_model, count_parameters
from preprocess import IMAGE_SIZE, create_dataloaders

BASE_DIR = Path(__file__).resolve().parent
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
CHARTS_DIR = BASE_DIR / "static" / "charts"


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one epoch of training (if optimizer is provided) or evaluation."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

    avg_loss = running_loss / total if total else 0.0
    accuracy = (correct / total) * 100.0 if total else 0.0
    return round(avg_loss, 4), round(accuracy, 2)


def train_single_model(
    model_name: str,
    loaders: dict[str, torch.utils.data.DataLoader],
    class_names: list[str],
    epochs: int,
    lr: float,
    image_size: int,
    device: torch.device,
    save_dir: Path,
) -> dict[str, Any]:
    """Train a single model ('mlp' or 'cnn') and save its best weights."""
    model = build_model(model_name, num_classes=len(class_names), image_size=image_size).to(device)
    params = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "valid_loss": [],
        "train_acc": [],
        "valid_acc": [],
    }

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    checkpoint_path = save_dir / f"best_{model_name}.pth"

    print(f"\n{'=' * 60}")
    print(f"Training {model_name.upper()} | Params: {params['total']:,} | Device: {device}")
    print(f"{'=' * 60}")

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer=optimizer)
        va_loss, va_acc = run_epoch(model, loaders["valid"], criterion, device, optimizer=None)

        history["train_loss"].append(tr_loss)
        history["valid_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["valid_acc"].append(va_acc)

        is_best = (va_acc > best_val_acc) or (va_acc == best_val_acc and va_loss < best_val_loss)
        if is_best:
            best_val_acc = va_acc
            best_val_loss = va_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "image_size": image_size,
                    "best_val_acc": best_val_acc,
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                },
                checkpoint_path,
            )

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {tr_loss:.4f}, Train Acc: {tr_acc:6.2f}% | "
            f"Val Loss: {va_loss:.4f}, Val Acc: {va_acc:6.2f}%"
            + ("  [BEST]" if is_best else "")
        )

    duration_sec = round(time.time() - start_time, 2)
    return {
        "model_name": model_name,
        "parameters": params,
        "epochs": epochs,
        "learning_rate": lr,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "final_train_acc": history["train_acc"][-1] if history["train_acc"] else 0.0,
        "final_val_acc": history["valid_acc"][-1] if history["valid_acc"] else 0.0,
        "duration_seconds": duration_sec,
        "checkpoint_path": str(checkpoint_path),
        "history": history,
    }


def save_training_charts(results: dict[str, Any], charts_dir: Path) -> None:
    """Generate Matplotlib training accuracy, loss, and model comparison charts."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    models_data = results.get("models", {})
    if not models_data:
        return

    # 1. Accuracy curves
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"cnn": ("#6d28d9", "#a78bfa"), "mlp": ("#0ea5e9", "#7dd3fc")}
    for name, info in models_data.items():
        hist = info["history"]
        ep = list(range(1, len(hist["train_acc"]) + 1))
        c_tr, c_va = colors.get(name, ("#4f46e5", "#a5b4fc"))
        ax.plot(ep, hist["train_acc"], label=f"{name.upper()} Train Acc", color=c_tr, linewidth=2.2)
        ax.plot(ep, hist["valid_acc"], label=f"{name.upper()} Val Acc", color=c_va, linewidth=2.2, linestyle="--")
    ax.set_title("Training vs. Validation Accuracy", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "training_accuracy_curves.png", dpi=160)
    plt.close()

    # 2. Loss curves
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, info in models_data.items():
        hist = info["history"]
        ep = list(range(1, len(hist["train_loss"]) + 1))
        c_tr, c_va = colors.get(name, ("#4f46e5", "#a5b4fc"))
        ax.plot(ep, hist["train_loss"], label=f"{name.upper()} Train Loss", color=c_tr, linewidth=2.2)
        ax.plot(ep, hist["valid_loss"], label=f"{name.upper()} Val Loss", color=c_va, linewidth=2.2, linestyle="--")
    ax.set_title("Training vs. Validation Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "training_loss_curves.png", dpi=160)
    plt.close()

    # 3. MLP vs CNN Comparison (if both trained)
    if "mlp" in models_data and "cnn" in models_data:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        labels = ["Best Val Accuracy (%)", "Final Train Accuracy (%)"]
        mlp_vals = [models_data["mlp"]["best_val_acc"], models_data["mlp"]["final_train_acc"]]
        cnn_vals = [models_data["cnn"]["best_val_acc"], models_data["cnn"]["final_train_acc"]]
        x = np.arange(len(labels))
        width = 0.34
        b1 = ax.bar(x - width / 2, mlp_vals, width, label="MLP Baseline", color="#38bdf8")
        b2 = ax.bar(x + width / 2, cnn_vals, width, label="CNN Main Model", color="#7c3aed")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 110)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("MLP Baseline vs. CNN Performance Comparison", fontsize=13, fontweight="bold")
        ax.bar_label(b1, fmt="%.1f%%", padding=3)
        ax.bar_label(b2, fmt="%.1f%%", padding=3)
        ax.legend()
        plt.tight_layout()
        plt.savefig(charts_dir / "mlp_vs_cnn_comparison.png", dpi=160)
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Tree Nuts MLP and CNN models.")
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--image_size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", choices=["both", "cnn", "mlp"], default="both")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, class_names, dataset_sizes = create_dataloaders(
        data_dir=args.data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    models_to_train = ["mlp", "cnn"] if args.model == "both" else [args.model]
    trained_models: dict[str, Any] = {}

    for m_name in models_to_train:
        trained_models[m_name] = train_single_model(
            model_name=m_name,
            loaders=loaders,
            class_names=class_names,
            epochs=args.epochs,
            lr=args.lr,
            image_size=args.image_size,
            device=device,
            save_dir=SAVED_MODELS_DIR,
        )

    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "image_size": args.image_size,
            "seed": args.seed,
            "optimizer": "Adam",
            "loss_function": "CrossEntropyLoss",
        },
        "class_names": class_names,
        "dataset_sizes": dataset_sizes,
        "models": trained_models,
    }

    history_path = SAVED_MODELS_DIR / "training_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_training_charts(summary, CHARTS_DIR)
    print(f"\nTraining complete! History saved to {history_path}")
    print(f"Charts saved to {CHARTS_DIR}")


if __name__ == "__main__":
    main()

