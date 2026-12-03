"""
Tree Nuts Image Classification — Deep Learning Models (MLP Baseline & Main CNN)
-------------------------------------------------------------------------------
Implements two PyTorch models for 10-class tree nut image classification:
  1. TreeNutMLP: A simple Multi-Layer Perceptron baseline to demonstrate why
     flattening raw RGB images has limitations for visual recognition.
  2. TreeNutCNN: A 4-block Convolutional Neural Network that learns hierarchical
     spatial features (edges, textures, nut shapes) with far fewer parameters.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from preprocess import IMAGE_SIZE, NUM_CHANNELS


class TreeNutMLP(nn.Module):
    """
    Baseline Multi-Layer Perceptron (MLP) for image classification.

    Architecture:
      Input (B, 3, 128, 128)
        -> Flatten -> (B, 49152)
        -> Linear(49152, 512) -> ReLU -> Dropout(0.3)
        -> Linear(512, 128)   -> ReLU -> Dropout(0.3)
        -> Linear(128, 10)    -> Logits (B, 10)

    Limitations for Image Data:
      - Flattening destroys 2D spatial relationships between neighboring pixels.
      - Not translation-invariant: shifting a nut slightly changes all input indices.
      - Massive first-layer parameter count (~25.1M weights) increases overfitting risk.
    """

    def __init__(
        self,
        num_classes: int = 10,
        image_size: int = IMAGE_SIZE,
        in_channels: int = NUM_CHANNELS,
    ) -> None:
        super().__init__()
        flat_dim = in_channels * image_size * image_size
        self.flatten = nn.Flatten()
        self.classifier = nn.Sequential(
            nn.Linear(flat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        return self.classifier(x)


class TreeNutCNN(nn.Module):
    """
    Main Convolutional Neural Network (CNN) for Tree Nuts Image Classification.

    Architecture (for 3 x 128 x 128 RGB input):
      Block 1: Conv2d(3->32, 3x3, pad=1) + BatchNorm2d + ReLU + MaxPool2d(2) -> (B, 32, 64, 64)
      Block 2: Conv2d(32->64, 3x3, pad=1) + BatchNorm2d + ReLU + MaxPool2d(2) -> (B, 64, 32, 32)
      Block 3: Conv2d(64->128, 3x3, pad=1) + BatchNorm2d + ReLU + MaxPool2d(2) -> (B, 128, 16, 16)
      Block 4: Conv2d(128->256, 3x3, pad=1) + BatchNorm2d + ReLU + MaxPool2d(2) -> (B, 256, 8, 8)
      Pool:    AdaptiveAvgPool2d((4, 4)) -> (B, 256, 4, 4)
      Flatten: (B, 4096)
      Head:    Linear(4096, 256) + ReLU + Dropout(0.4) + Linear(256, 10)
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: Low-level edges and colors
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: Shell/kernel textures and curves
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: Part-level patterns (wrinkles, ridges, tips)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 4: High-level nut silhouette & object representations
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.flatten = nn.Flatten()
        self.classifier = nn.Sequential(
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.flatten(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def build_model(
    model_name: str,
    num_classes: int = 10,
    image_size: int = IMAGE_SIZE,
) -> nn.Module:
    """Factory function to instantiate 'mlp' or 'cnn'."""
    key = model_name.strip().lower()
    if key == "mlp":
        return TreeNutMLP(num_classes=num_classes, image_size=image_size)
    if key == "cnn":
        return TreeNutCNN(num_classes=num_classes)
    raise ValueError(f"Unknown model name '{model_name}'. Expected 'mlp' or 'cnn'.")


def get_model_architecture_info(
    num_classes: int = 10, image_size: int = IMAGE_SIZE
) -> dict[str, Any]:
    """
    Compute exact parameter counts and layer-by-layer tensor shapes for
    both TreeNutMLP and TreeNutCNN using a dummy input tensor.
    """
    dummy = torch.zeros(1, NUM_CHANNELS, image_size, image_size)

    mlp = TreeNutMLP(num_classes=num_classes, image_size=image_size)
    cnn = TreeNutCNN(num_classes=num_classes)

    with torch.no_grad():
        mlp_out = mlp(dummy)
        cnn_out = cnn(dummy)

    cnn_layers = [
        {
            "layer": "Input Tensor",
            "output_shape": f"(B, 3, {image_size}, {image_size})",
            "purpose": "Normalized RGB image batch",
        },
        {
            "layer": "Conv Block 1 (Conv2d 3->32 + BN + ReLU + MaxPool)",
            "output_shape": f"(B, 32, {image_size // 2}, {image_size // 2})",
            "purpose": "Detects low-level edges, color gradients, and borders",
        },
        {
            "layer": "Conv Block 2 (Conv2d 32->64 + BN + ReLU + MaxPool)",
            "output_shape": f"(B, 64, {image_size // 4}, {image_size // 4})",
            "purpose": "Captures surface textures (smooth almond vs wrinkled walnut)",
        },
        {
            "layer": "Conv Block 3 (Conv2d 64->128 + BN + ReLU + MaxPool)",
            "output_shape": f"(B, 128, {image_size // 8}, {image_size // 8})",
            "purpose": "Learns mid-level nut parts, shell curves, and patterns",
        },
        {
            "layer": "Conv Block 4 (Conv2d 128->256 + BN + ReLU + MaxPool)",
            "output_shape": f"(B, 256, {image_size // 16}, {image_size // 16})",
            "purpose": "Extracts high-level semantic nut features",
        },
        {
            "layer": "AdaptiveAvgPool2d((4, 4))",
            "output_shape": "(B, 256, 4, 4)",
            "purpose": "Ensures fixed spatial feature map size before flattening",
        },
        {
            "layer": "Flatten",
            "output_shape": "(B, 4096)",
            "purpose": "Reshapes 3D feature maps into a 1D feature vector",
        },
        {
            "layer": "Linear(4096 -> 256) + ReLU + Dropout(0.4)",
            "output_shape": "(B, 256)",
            "purpose": "Combines high-level features with regularization against overfitting",
        },
        {
            "layer": f"Linear(256 -> {num_classes})",
            "output_shape": f"(B, {num_classes})",
            "purpose": "Produces raw class logits for the 10 tree nut classes",
        },
    ]

    mlp_layers = [
        {
            "layer": "Input Tensor",
            "output_shape": f"(B, 3, {image_size}, {image_size})",
            "purpose": "Normalized RGB image batch",
        },
        {
            "layer": "Flatten",
            "output_shape": f"(B, {NUM_CHANNELS * image_size * image_size})",
            "purpose": "Unrolls 3D RGB image into a 1D vector (loses spatial locality)",
        },
        {
            "layer": f"Linear({NUM_CHANNELS * image_size * image_size} -> 512) + ReLU + Dropout(0.3)",
            "output_shape": "(B, 512)",
            "purpose": "Dense projection of raw pixels with ReLU non-linearity",
        },
        {
            "layer": "Linear(512 -> 128) + ReLU + Dropout(0.3)",
            "output_shape": "(B, 128)",
            "purpose": "Second hidden representation layer",
        },
        {
            "layer": f"Linear(128 -> {num_classes})",
            "output_shape": f"(B, {num_classes})",
            "purpose": "Produces raw class logits for the 10 tree nut classes",
        },
    ]

    return {
        "input_shape": [NUM_CHANNELS, image_size, image_size],
        "num_classes": num_classes,
        "mlp": {
            "name": "TreeNutMLP (Baseline)",
            "parameters": count_parameters(mlp),
            "output_shape": list(mlp_out.shape),
            "layers": mlp_layers,
        },
        "cnn": {
            "name": "TreeNutCNN (Main Model)",
            "parameters": count_parameters(cnn),
            "output_shape": list(cnn_out.shape),
            "layers": cnn_layers,
        },
    }


if __name__ == "__main__":
    info = get_model_architecture_info()
    print(f"MLP Params: {info['mlp']['parameters']['total']:,} | Output: {info['mlp']['output_shape']}")
    print(f"CNN Params: {info['cnn']['parameters']['total']:,} | Output: {info['cnn']['output_shape']}")

