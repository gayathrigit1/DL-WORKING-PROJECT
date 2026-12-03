"""
Tree Nuts Image Classification — Flask Web Application & API
------------------------------------------------------------
Serves the interactive Deep Learning Analytics Dashboard, Dataset Explorer,
Model Architecture & Training Views, Evaluation Visualizations, and
Live Tree Nut Image Prediction Interface.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import torch
from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from PIL import Image, UnidentifiedImageError

from ANN import predict_ann_image
from load_data import (
    DEFAULT_DATA_DIR,
    DEFAULT_EXPLORATION_DIR,
    get_folder_tree,
    get_sample_images,
    load_dataset_summary,
)
from logic_gates import run_logic_gates_suite
from model import build_model, get_model_architecture_info
from preprocess import IMAGE_SIZE, get_preprocessing_config, preprocess_single_image
from ResNet import predict_resnet_image

BASE_DIR = Path(__file__).resolve().parent
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
CHARTS_DIR = BASE_DIR / "static" / "charts"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_trained_model(model_name: str = "cnn") -> tuple[torch.nn.Module, list[str], int] | None:
    ckpt_path = SAVED_MODELS_DIR / f"best_{model_name}.pth"
    if not ckpt_path.exists():
        return None
    device = torch.device("cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names: list[str] = ckpt["class_names"]
    image_size: int = int(ckpt.get("image_size", IMAGE_SIZE))
    model = build_model(model_name, num_classes=len(class_names), image_size=image_size).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, class_names, image_size


# ---------------------------------------------------------------------------
# Page Routes
# ---------------------------------------------------------------------------


@app.route("/")
def index() -> str:
    summary = load_dataset_summary()
    folder_tree = get_folder_tree()
    samples = get_sample_images(per_class=1, split="train")
    training = _load_json_if_exists(SAVED_MODELS_DIR / "training_history.json")
    evaluation = _load_json_if_exists(SAVED_MODELS_DIR / "evaluation_results.json")
    gates = run_logic_gates_suite()
    return render_template(
        "index.html",
        active_page="dashboard",
        summary=summary,
        folder_tree=folder_tree,
        samples=samples,
        training=training,
        evaluation=evaluation,
        gates=gates,
    )


@app.route("/dataset")
def dataset_info() -> str:
    summary = load_dataset_summary()
    folder_tree = get_folder_tree()
    samples = get_sample_images(per_class=2, split="train")
    return render_template(
        "dataset_explore.html",
        active_page="dataset",
        page_mode="dataset",
        summary=summary,
        folder_tree=folder_tree,
        samples=samples,
    )


@app.route("/exploration")
def data_exploration() -> str:
    summary = load_dataset_summary()
    folder_tree = get_folder_tree()
    samples = get_sample_images(per_class=2, split="train")
    return render_template(
        "dataset_explore.html",
        active_page="exploration",
        page_mode="exploration",
        summary=summary,
        folder_tree=folder_tree,
        samples=samples,
    )


@app.route("/preprocessing")
def preprocessing_page() -> str:
    summary = load_dataset_summary()
    prep_config = get_preprocessing_config()
    samples = get_sample_images(per_class=1, split="train")[:4]
    return render_template(
        "preprocessing.html",
        active_page="preprocessing",
        summary=summary,
        prep_config=prep_config,
        samples=samples,
    )


@app.route("/model")
def model_page() -> str:
    summary = load_dataset_summary()
    arch_info = get_model_architecture_info(num_classes=summary["number_of_classes"])
    return render_template(
        "model.html",
        active_page="model",
        summary=summary,
        arch_info=arch_info,
    )


@app.route("/training")
def training_page() -> str:
    summary = load_dataset_summary()
    training = _load_json_if_exists(SAVED_MODELS_DIR / "training_history.json")
    charts = {
        "accuracy": (CHARTS_DIR / "training_accuracy_curves.png").exists(),
        "loss": (CHARTS_DIR / "training_loss_curves.png").exists(),
        "comparison": (CHARTS_DIR / "mlp_vs_cnn_comparison.png").exists(),
    }
    return render_template(
        "training.html",
        active_page="training",
        summary=summary,
        training=training,
        charts=charts,
    )


@app.route("/evaluation")
def evaluation_page() -> str:
    summary = load_dataset_summary()
    evaluation = _load_json_if_exists(SAVED_MODELS_DIR / "evaluation_results.json")
    charts = {
        "cm_raw": (CHARTS_DIR / "confusion_matrix_cnn.png").exists(),
        "cm_norm": (CHARTS_DIR / "confusion_matrix_normalized_cnn.png").exists(),
        "per_class_metrics": (CHARTS_DIR / "per_class_metrics_cnn.png").exists(),
        "per_class_acc": (CHARTS_DIR / "per_class_accuracy_cnn.png").exists(),
        "test_comp": (CHARTS_DIR / "mlp_vs_cnn_test_comparison.png").exists(),
    }
    return render_template(
        "evaluation.html",
        active_page="evaluation",
        summary=summary,
        evaluation=evaluation,
        charts=charts,
    )


@app.route("/predict")
def predict_page() -> str:
    summary = load_dataset_summary()
    model_ready = (SAVED_MODELS_DIR / "best_cnn.pth").exists()
    return render_template(
        "predict.html",
        active_page="predict",
        summary=summary,
        model_ready=model_ready,
    )


@app.route("/logic-gates")
def logic_gates_page() -> str:
    summary = load_dataset_summary()
    gates_data = run_logic_gates_suite()
    return render_template(
        "logic_gates.html",
        active_page="logic_gates",
        summary=summary,
        gates=gates_data,
    )


@app.route("/perceptron-and")
def perceptron_and_page() -> str:
    summary = load_dataset_summary()
    gates_data = run_logic_gates_suite()
    return render_template(
        "gate_page.html",
        active_page="perceptron_and",
        summary=summary,
        gate=gates_data["perceptron_and"],
    )


@app.route("/perceptron-or")
def perceptron_or_page() -> str:
    summary = load_dataset_summary()
    gates_data = run_logic_gates_suite()
    return render_template(
        "gate_page.html",
        active_page="perceptron_or",
        summary=summary,
        gate=gates_data["perceptron_or"],
    )


@app.route("/mlp-xor")
def mlp_xor_page() -> str:
    summary = load_dataset_summary()
    gates_data = run_logic_gates_suite()
    return render_template(
        "gate_page.html",
        active_page="mlp_xor",
        summary=summary,
        gate=gates_data["mlp_xor"],
    )


def _build_model_page_info(model_key: str) -> dict[str, Any]:
    if model_key in ("ann", "resnet"):
        json_name = "ann_results.json" if model_key == "ann" else "resnet_results.json"
        data = _load_json_if_exists(SAVED_MODELS_DIR / json_name)
        is_ann = model_key == "ann"
        meta = {
            "model_key": model_key,
            "short_name": "ANN" if is_ann else "ResNet18",
            "title": "ANN Classification" if is_ann else "ResNet18 Classification",
            "subtitle": (
                "Artificial Neural Network with BatchNorm & Dropout (ANN.py)"
                if is_ann
                else "Transfer Learning with Pretrained ResNet18 (ResNet.py)"
            ),
            "source_file": "ANN.py" if is_ann else "ResNet.py",
            "run_cmd": "python ANN.py" if is_ann else "python ResNet.py",
            "description": (
                "Flattens 64x64 RGB images into 12,288 features and passes them through three dense layers "
                "with BatchNorm1d, ReLU, and Dropout for 10-class tree nut classification."
                if is_ann
                else "Uses torchvision's ResNet18 residual convolutional backbone with a custom 10-class "
                     "classification head on 224x224 RGB images."
            ),
        }
        if not data:
            return {**meta, "available": False}
        cm_file = "ann_confusion_matrix.png" if is_ann else "resnet_confusion_matrix.png"
        macro = data["classification_report"]["macro avg"]
        return {
            **meta,
            "available": True,
            "architecture": data["architecture"],
            "parameters_total": data["parameters"]["total"],
            "config": data["config"],
            "class_names": data["class_names"],
            "best_epoch": data["best_epoch"],
            "best_val_acc": data["best_val_acc"],
            "final_train_acc": data["final_train_acc"],
            "final_train_loss": data["history"]["train_loss"][-1],
            "duration_seconds": data["duration_seconds"],
            "test_loss": data["test_loss"],
            "test_accuracy": data["test_accuracy"],
            "precision_macro": round(macro["precision"] * 100.0, 2),
            "recall_macro": round(macro["recall"] * 100.0, 2),
            "f1_macro": round(macro["f1-score"] * 100.0, 2),
            "correct_predictions": data["correct_predictions"],
            "test_samples": data["test_samples"],
            "history": data["history"],
            "classification_report": data["classification_report"],
            "cm_chart_url": f"/static/charts/{cm_file}" if (CHARTS_DIR / cm_file).exists() else None,
        }

    # MLP or CNN from training_history.json & evaluation_results.json
    training = _load_json_if_exists(SAVED_MODELS_DIR / "training_history.json")
    evaluation = _load_json_if_exists(SAVED_MODELS_DIR / "evaluation_results.json")
    is_cnn = model_key == "cnn"
    meta = {
        "model_key": model_key,
        "short_name": "CNN" if is_cnn else "MLP",
        "title": "CNN Classification" if is_cnn else "MLP Classification",
        "subtitle": (
            "4-Block Convolutional Neural Network (model.py / train.py)"
            if is_cnn
            else "Baseline Multi-Layer Perceptron (model.py / train.py)"
        ),
        "source_file": "model.py & train.py",
        "run_cmd": "python train.py && python evaluate.py",
        "description": (
            "Learns hierarchical 2D spatial features (edges, shell textures, nut shapes) via 4 Conv2d + "
            "BatchNorm2d + ReLU + MaxPool2d blocks followed by AdaptiveAvgPool2d and a dense classifier."
            if is_cnn
            else "Baseline Multi-Layer Perceptron that flattens 128x128 RGB images into 49,152 features "
                 "to demonstrate why spatial convolutions outperform dense-only layers on images."
        ),
    }
    tr_m = (training or {}).get("models", {}).get(model_key)
    ev_m = (evaluation or {}).get("models", {}).get(model_key)
    if not tr_m or not ev_m:
        return {**meta, "available": False}

    cm_file = "confusion_matrix_cnn.png" if is_cnn else "confusion_matrix_mlp.png"
    macro = ev_m["classification_report"]["macro avg"]
    return {
        **meta,
        "available": True,
        "architecture": (
            "4-Block CNN + AdaptiveAvgPool2d (1.44M params)"
            if is_cnn
            else "3-Layer MLP (49152 -> 512 -> 128 -> 10)"
        ),
        "parameters_total": tr_m["parameters"]["total"],
        "config": training["config"],
        "class_names": ev_m["class_names"],
        "best_epoch": tr_m["best_epoch"],
        "best_val_acc": tr_m["best_val_acc"],
        "final_train_acc": tr_m["final_train_acc"],
        "final_train_loss": tr_m["history"]["train_loss"][-1],
        "duration_seconds": tr_m["duration_seconds"],
        "test_loss": ev_m["test_loss"],
        "test_accuracy": ev_m["test_accuracy"],
        "precision_macro": round(macro["precision"] * 100.0, 2),
        "recall_macro": round(macro["recall"] * 100.0, 2),
        "f1_macro": round(macro["f1-score"] * 100.0, 2),
        "correct_predictions": ev_m["correct_predictions"],
        "test_samples": ev_m["test_samples"],
        "history": tr_m["history"],
        "classification_report": ev_m["classification_report"],
        "cm_chart_url": f"/static/charts/{cm_file}" if (CHARTS_DIR / cm_file).exists() else None,
    }


@app.route("/ann")
def ann_page() -> str:
    return render_template(
        "model_page.html",
        active_page="ann",
        summary=load_dataset_summary(),
        model_info=_build_model_page_info("ann"),
    )


@app.route("/mlp")
def mlp_page() -> str:
    return render_template(
        "model_page.html",
        active_page="mlp",
        summary=load_dataset_summary(),
        model_info=_build_model_page_info("mlp"),
    )


@app.route("/cnn")
def cnn_page() -> str:
    return render_template(
        "model_page.html",
        active_page="cnn",
        summary=load_dataset_summary(),
        model_info=_build_model_page_info("cnn"),
    )


@app.route("/resnet")
def resnet_page() -> str:
    return render_template(
        "model_page.html",
        active_page="resnet",
        summary=load_dataset_summary(),
        model_info=_build_model_page_info("resnet"),
    )


@app.route("/comparison")
def comparison_page() -> str:
    summary = load_dataset_summary()
    specs = [
        ("ann", "ANN (TreeNutANN)", "/ann"),
        ("mlp", "MLP (Baseline)", "/mlp"),
        ("cnn", "CNN (4-Block)", "/cnn"),
        ("resnet", "ResNet18 (Transfer Learning)", "/resnet"),
    ]
    rows = []
    avail_count = 0
    for key, label, url in specs:
        info = _build_model_page_info(key)
        if info["available"]:
            avail_count += 1
            rows.append(
                {
                    "name": label,
                    "url": url,
                    "available": True,
                    "architecture": info["architecture"],
                    "parameters": info["parameters_total"],
                    "train_acc": info["final_train_acc"],
                    "val_acc": info["best_val_acc"],
                    "test_acc": info["test_accuracy"],
                    "train_loss": info["final_train_loss"],
                    "test_loss": info["test_loss"],
                    "precision": info["precision_macro"],
                    "recall": info["recall_macro"],
                    "f1_score": info["f1_macro"],
                    "duration_seconds": info["duration_seconds"],
                }
            )
        else:
            rows.append(
                {
                    "name": label,
                    "url": url,
                    "available": False,
                    "architecture": info["subtitle"],
                }
            )
    avail_rows = [r for r in rows if r["available"]]
    best_model = max(avail_rows, key=lambda r: r["test_acc"]) if avail_rows else None
    return render_template(
        "comparison.html",
        active_page="comparison",
        summary=summary,
        comparison_rows=rows,
        available_count=avail_count,
        best_model=best_model,
    )


@app.route("/api/logic-gates", methods=["GET", "POST"])
def api_logic_gates():
    payload = request.get_json(silent=True) or {}
    p_epochs = int(payload.get("perceptron_epochs", request.args.get("perceptron_epochs", 20)))
    m_epochs = int(payload.get("mlp_epochs", request.args.get("mlp_epochs", 10000)))
    seed = int(payload.get("seed", request.args.get("seed", 42)))
    p_epochs = max(5, min(p_epochs, 500))
    m_epochs = max(100, min(m_epochs, 20000))
    return jsonify(run_logic_gates_suite(perceptron_epochs=p_epochs, mlp_epochs=m_epochs, seed=seed))


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------


@app.route("/api/dashboard")
def api_dashboard():
    summary = load_dataset_summary()
    folder_tree = get_folder_tree()
    samples = get_sample_images(per_class=1, split="train")
    training = _load_json_if_exists(SAVED_MODELS_DIR / "training_history.json")
    evaluation = _load_json_if_exists(SAVED_MODELS_DIR / "evaluation_results.json")
    return jsonify(
        {
            "summary": summary,
            "folder_tree": folder_tree,
            "samples": samples,
            "training_available": training is not None,
            "evaluation_available": evaluation is not None,
        }
    )


@app.route("/api/samples")
def api_samples():
    split = request.args.get("split", "train")
    per_class = request.args.get("per_class", default=2, type=int)
    per_class = max(1, min(per_class, 10))
    samples = get_sample_images(per_class=per_class, split=split)
    return jsonify({"split": split, "count": len(samples), "samples": samples})


@app.route("/api/training")
def api_training():
    training = _load_json_if_exists(SAVED_MODELS_DIR / "training_history.json")
    if training is None:
        return jsonify({"available": False, "message": "Training has not been run yet."})
    return jsonify({"available": True, "data": training})


@app.route("/api/evaluation")
def api_evaluation():
    evaluation = _load_json_if_exists(SAVED_MODELS_DIR / "evaluation_results.json")
    if evaluation is None:
        return jsonify({"available": False, "message": "Model evaluation not yet available."})
    return jsonify({"available": True, "data": evaluation})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided in the request."}), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return jsonify({"error": "Please select an image file to upload."}), 400

    model_name = request.form.get("model", "cnn").lower()
    if model_name not in ("cnn", "mlp", "ann", "resnet"):
        model_name = "cnn"

    try:
        raw_bytes = file.read()
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify(
            {
                "error": (
                    "Invalid image file. Please upload a valid JPEG, PNG, BMP, or WEBP image."
                )
            }
        ), 400

    preview_buf = io.BytesIO()
    img.resize((224, 224)).save(preview_buf, format="JPEG", quality=88)
    preview_b64 = base64.b64encode(preview_buf.getvalue()).decode("ascii")
    preview_url = f"data:image/jpeg;base64,{preview_b64}"

    if model_name in ("ann", "resnet"):
        try:
            res = predict_ann_image(img) if model_name == "ann" else predict_resnet_image(img)
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503
        return jsonify(
            {
                **res,
                "preview_data_url": preview_url,
                "original_size": {"width": img.width, "height": img.height},
            }
        )

    loaded = _load_trained_model(model_name)
    if loaded is None:
        return jsonify(
            {
                "error": (
                    f"Trained {model_name.upper()} model weights not found. "
                    "Please run `python train.py` first."
                )
            }
        ), 503

    model, class_names, image_size = loaded

    tensor = preprocess_single_image(img, image_size=image_size)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()

    scored = [
        {"class_name": cls, "probability": round(float(p) * 100.0, 2)}
        for cls, p in zip(class_names, probs)
    ]
    scored_sorted = sorted(scored, key=lambda x: x["probability"], reverse=True)
    top_pred = scored_sorted[0]

    # Create preview data URL
    preview_buf = io.BytesIO()
    img.resize((224, 224)).save(preview_buf, format="JPEG", quality=88)
    preview_b64 = base64.b64encode(preview_buf.getvalue()).decode("ascii")

    return jsonify(
        {
            "model_used": model_name.upper(),
            "predicted_class": top_pred["class_name"],
            "confidence": top_pred["confidence"] if "confidence" in top_pred else top_pred["probability"],
            "probabilities": scored_sorted,
            "all_classes_ordered": scored,
            "preview_data_url": f"data:image/jpeg;base64,{preview_b64}",
            "original_size": {"width": img.width, "height": img.height},
        }
    )


# ---------------------------------------------------------------------------
# Safe Static Dataset & Exploration Image Serving
# ---------------------------------------------------------------------------


@app.route("/dataset-image/<path:rel_path>")
def serve_dataset_image(rel_path: str):
    """Safely serve actual images from the dataset directory."""
    target = (DEFAULT_DATA_DIR / rel_path).resolve()
    try:
        target.relative_to(DEFAULT_DATA_DIR.resolve())
    except ValueError:
        abort(403)
    if not target.exists() or not target.is_file():
        abort(404)
    return send_from_directory(str(target.parent), target.name)


@app.route("/exploration-file/<path:filename>")
def serve_exploration_file(filename: str):
    """Safely serve generated exploration plots from `exploration_output/`."""
    target = (DEFAULT_EXPLORATION_DIR / filename).resolve()
    try:
        target.relative_to(DEFAULT_EXPLORATION_DIR.resolve())
    except ValueError:
        abort(403)
    if not target.exists() or not target.is_file():
        abort(404)
    return send_from_directory(str(target.parent), target.name)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)

