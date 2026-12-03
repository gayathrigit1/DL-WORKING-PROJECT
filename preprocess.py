"""
Tree Nuts Image Classification — Image Preprocessing & DataLoader Pipeline
--------------------------------------------------------------------------
Prepares raw JPEG images from `train/`, `valid/`, and `test/` folders into
normalized PyTorch tensors suitable for both the baseline MLP and main CNN.

Every preprocessing step is documented below to explain why it is required
for deep learning image classification.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from load_data import DEFAULT_DATA_DIR, get_split_paths

# Consistent spatial resolution used across preprocessing, training, and inference.
# 128x128 preserves fine nut surface textures while remaining fast on CPU.
IMAGE_SIZE: int = 128
NUM_CHANNELS: int = 3

# Standard RGB channel-wise normalization statistics
NORM_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
NORM_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Educational documentation of each preprocessing step (also shown on the web UI)
PREPROCESSING_STEPS: list[dict[str, str]] = [
    {
        "step": "1. RGB Color Mode Enforcement",
        "operation": "Image.convert('RGB')",
        "why": (
            "Ensures every input image has exactly 3 color channels (Red, Green, Blue), "
            "preventing channel-mismatch errors if an uploaded image is grayscale (1 channel) "
            "or RGBA (4 channels with transparency)."
        ),
    },
    {
        "step": "2. Spatial Resizing",
        "operation": f"Resize(({IMAGE_SIZE}, {IMAGE_SIZE}))",
        "why": (
            "Neural networks with fully connected layers require fixed-size input tensors. "
            f"Resizing all images to {IMAGE_SIZE}x{IMAGE_SIZE} guarantees uniform tensor "
            "dimensions across every mini-batch."
        ),
    },
    {
        "step": "3. Training Data Augmentation (Train Only)",
        "operation": "RandomHorizontalFlip(p=0.5), RandomRotation(15)",
        "why": (
            "With 1,163 training images across 10 classes, mild geometric augmentations "
            "increase effective visual diversity and reduce overfitting without altering "
            "the nut species."
        ),
    },
    {
        "step": "4. Tensor Conversion & Scaling",
        "operation": "ToTensor()",
        "why": (
            "Converts PIL images from HxWxC uint8 [0, 255] into PyTorch FloatTensors "
            "of shape (C, H, W) scaled to [0.0, 1.0]."
        ),
    },
    {
        "step": "5. Channel-Wise Normalization",
        "operation": f"Normalize(mean={NORM_MEAN}, std={NORM_STD})",
        "why": (
            "Centers pixel values around zero with unit variance per RGB channel, "
            "stabilizing gradients and helping Adam converge faster."
        ),
    },
    {
        "step": "6. Mini-Batch Loading & Shuffling",
        "operation": "DataLoader(batch_size=32, shuffle=True for train)",
        "why": (
            "Groups images into mini-batches for memory-efficient gradient updates. "
            "Shuffling the training set every epoch prevents the model from memorizing "
            "class or file order."
        ),
    },
]


def get_train_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Return preprocessing + mild augmentation pipeline for the training split."""
    return transforms.Compose(
        [
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ]
    )


def get_eval_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Return deterministic preprocessing pipeline for validation, test, and inference."""
    return transforms.Compose(
        [
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ]
    )


def preprocess_single_image(
    image: Image.Image, image_size: int = IMAGE_SIZE
) -> torch.Tensor:
    """Preprocess a single PIL Image into a (1, 3, H, W) tensor for model inference."""
    transform = get_eval_transforms(image_size=image_size)
    tensor = transform(image)
    return tensor.unsqueeze(0)


def create_dataloaders(
    data_dir: Path = DEFAULT_DATA_DIR,
    image_size: int = IMAGE_SIZE,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[dict[str, DataLoader], list[str], dict[str, int]]:
    """
    Create PyTorch DataLoaders for train, valid, and test splits.

    Returns:
        loaders: dict with keys 'train', 'valid', 'test'
        class_names: sorted list of class folder names
        dataset_sizes: dict mapping split name to image count
    """
    split_paths = get_split_paths(data_dir)
    train_tf = get_train_transforms(image_size=image_size)
    eval_tf = get_eval_transforms(image_size=image_size)

    generator = torch.Generator().manual_seed(seed)

    datasets_map: dict[str, datasets.ImageFolder] = {}
    loaders: dict[str, DataLoader] = {}
    dataset_sizes: dict[str, int] = {}

    for split in ("train", "valid", "test"):
        if split not in split_paths:
            raise FileNotFoundError(f"Expected '{split}' folder in {data_dir}")
        tf = train_tf if split == "train" else eval_tf
        ds = datasets.ImageFolder(root=str(split_paths[split]), transform=tf)
        datasets_map[split] = ds
        dataset_sizes[split] = len(ds)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            generator=generator if split == "train" else None,
        )

    class_names = datasets_map["train"].classes
    return loaders, class_names, dataset_sizes


def get_preprocessing_config() -> dict[str, Any]:
    """Return structured preprocessing configuration for documentation and UI."""
    return {
        "image_size": IMAGE_SIZE,
        "input_shape": [NUM_CHANNELS, IMAGE_SIZE, IMAGE_SIZE],
        "color_mode": "RGB",
        "normalization_mean": list(NORM_MEAN),
        "normalization_std": list(NORM_STD),
        "steps": PREPROCESSING_STEPS,
    }


if __name__ == "__main__":
    loaders, classes, sizes = create_dataloaders(batch_size=32)
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Split sizes: {sizes}")
    images, labels = next(iter(loaders["train"]))
    print(f"Sample train batch -> images: {images.shape}, labels: {labels.shape}")

