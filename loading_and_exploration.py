"""
Tree Nuts Image Classification — Data Loading & Exploration
--------------------------------------------------------
Run:
    python loading_and_exploration.py --data_dir "C:/path/to/dataset"

Expected (common) structure:
    dataset/
      train/<class_name>/*.jpg
      valid/<class_name>/*.jpg
      test/<class_name>/*.jpg

The script detects split/class folders automatically, explores image files,
checks readability and dimensions, creates plots/sample grids, and writes
machine-readable summaries for a future frontend dashboard.

Install:
    pip install pillow pandas matplotlib
Optional TensorFlow image loading:
    pip install tensorflow
    python loading_and_exploration.py --data_dir "..." --tensorflow

No dataset values are hard-coded; all results are computed from your files.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
COMMON_SPLITS = ("train", "training", "valid", "validation", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load and explore an image classification dataset.")
    parser.add_argument("--data_dir", required=True, help="Path to the downloaded dataset root folder")
    parser.add_argument("--output_dir", default="exploration_output", help="Folder for generated reports and plots")
    parser.add_argument("--samples_per_class", type=int, default=4, help="Maximum sample images per class")
    parser.add_argument("--tensorflow", action="store_true", help="Also create TensorFlow datasets (optional)")
    parser.add_argument("--image_size", type=int, default=224, help="Target image size for TensorFlow loading")
    parser.add_argument("--batch_size", type=int, default=32, help="TensorFlow batch size")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def discover_splits(root: Path) -> dict[str, Path]:
    """Find recognized split directories at root or one directory below root."""
    found: dict[str, Path] = {}
    for parent in [root, *[p for p in root.iterdir() if p.is_dir()]]:
        for child in parent.iterdir():
            if child.is_dir() and child.name.lower() in COMMON_SPLITS:
                found.setdefault(child.name.lower(), child)
    # Prefer conventional names and keep one folder for each logical split.
    return found


def infer_split_name(name: str) -> str:
    name = name.lower()
    if name in {"training", "train"}:
        return "train"
    if name in {"validation", "valid", "val"}:
        return "valid"
    if name == "test":
        return "test"
    return name


def list_class_folders(split_dir: Path) -> list[Path]:
    return sorted([p for p in split_dir.iterdir() if p.is_dir()], key=lambda p: p.name.lower())


def image_files(folder: Path) -> list[Path]:
    return sorted([p for p in folder.rglob("*") if p.is_file() and is_image(p)])


def inspect_images(paths: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    records: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for path in paths:
        try:
            with Image.open(path) as img:
                width, height = img.size
                mode = img.mode
                fmt = img.format or path.suffix.replace(".", "").upper()
                records.append({
                    "file_path": str(path.resolve()),
                    "file_name": path.name,
                    "class_name": path.parent.name,
                    "width": width,
                    "height": height,
                    "aspect_ratio": round(width / height, 4) if height else None,
                    "color_mode": mode,
                    "format": fmt,
                    "file_size_kb": round(path.stat().st_size / 1024, 2),
                })
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            errors.append({"file_path": str(path), "error": str(exc)})
    return records, errors


def save_class_distribution(counts: dict[str, int], output: Path, split: str) -> None:
    if not counts:
        return
    labels = list(counts.keys())
    values = list(counts.values())
    plt.figure(figsize=(max(10, len(labels) * 0.7), 6))
    bars = plt.bar(labels, values)
    plt.title(f"Image Count by Class — {split.title()} Set")
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=45, ha="right")
    plt.bar_label(bars, padding=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(output / f"class_distribution_{split}.png", dpi=160)
    plt.close()


def save_sample_grid(class_to_paths: dict[str, list[Path]], output: Path,
                     samples_per_class: int, seed: int) -> None:
    random.seed(seed)
    selections: list[tuple[str, Path]] = []
    for class_name, paths in class_to_paths.items():
        if paths:
            picks = random.sample(paths, min(samples_per_class, len(paths)))
            selections.extend((class_name, p) for p in picks)

    if not selections:
        return

    columns = min(5, max(1, len(selections)))
    rows = (len(selections) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 3, rows * 3))
    axes_list = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for ax, (label, path) in zip(axes_list, selections):
        try:
            with Image.open(path) as img:
                ax.imshow(img.convert("RGB"))
            ax.set_title(label, fontsize=9)
            ax.axis("off")
        except Exception:
            ax.text(0.5, 0.5, "Unable to display", ha="center", va="center")
            ax.axis("off")

    for ax in axes_list[len(selections):]:
        ax.axis("off")

    fig.suptitle("Sample Images with Class Labels", fontsize=15)
    plt.tight_layout()
    plt.savefig(output / "sample_images.png", dpi=160)
    plt.close()


def create_tensorflow_datasets(split_dirs: dict[str, Path], image_size: int, batch_size: int) -> None:
    try:
        import tensorflow as tf
    except ImportError:
        print("\nTensorFlow is not installed. Skipping optional TensorFlow dataset loading.")
        print("Install with: pip install tensorflow")
        return

    print("\nTensorFlow image_dataset_from_directory results:")
    for split, directory in split_dirs.items():
        ds = tf.keras.utils.image_dataset_from_directory(
            str(directory),
            image_size=(image_size, image_size),
            batch_size=batch_size,
            shuffle=(split == "train"),
            seed=42,
        )
        print(f"  {split}: classes={ds.class_names}, batches={len(ds)}")


def main() -> None:
    args = parse_args()
    root = Path(args.data_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    if not root.exists() or not root.is_dir():
        raise SystemExit(f"Dataset folder does not exist: {root}")

    split_dirs_raw = discover_splits(root)
    if not split_dirs_raw:
        raise SystemExit(
            "Could not find train/valid/test split folders. "
            "Please check the dataset folder structure and pass its root using --data_dir."
        )

    split_dirs: dict[str, Path] = {}
    for original_name, path in split_dirs_raw.items():
        split_dirs.setdefault(infer_split_name(original_name), path)

    all_records: list[dict[str, Any]] = []
    all_errors: list[dict[str, str]] = []
    split_summary: dict[str, Any] = {}
    global_classes: set[str] = set()
    class_to_paths_for_samples: dict[str, list[Path]] = {}

    print("=" * 65)
    print("TREE NUTS IMAGE CLASSIFICATION — DATA LOADING & EXPLORATION")
    print("=" * 65)
    print(f"Dataset root: {root}")
    print(f"Output folder: {output}")

    for split, split_dir in split_dirs.items():
        class_folders = list_class_folders(split_dir)
        counts: dict[str, int] = {}
        split_paths: list[Path] = []

        for class_folder in class_folders:
            paths = image_files(class_folder)
            counts[class_folder.name] = len(paths)
            split_paths.extend(paths)
            global_classes.add(class_folder.name)
            class_to_paths_for_samples.setdefault(class_folder.name, paths)

        # If images are directly inside a split folder, report them as an unlabelled folder.
        direct_images = [p for p in split_dir.iterdir() if p.is_file() and is_image(p)]
        if direct_images:
            counts["(images directly in split folder)"] = len(direct_images)
            split_paths.extend(direct_images)

        records, errors = inspect_images(split_paths)
        for record in records:
            record["split"] = split
        all_records.extend(records)
        all_errors.extend(errors)

        readable_counts = Counter(r["class_name"] for r in records)
        summary_counts = {name: int(count) for name, count in counts.items()}
        split_summary[split] = {
            "folder": str(split_dir.resolve()),
            "image_count_found": len(split_paths),
            "readable_image_count": len(records),
            "unreadable_image_count": len(errors),
            "class_count": len(class_folders),
            "class_counts": summary_counts,
        }

        print(f"\n[{split.upper()}]")
        print(f"Folder: {split_dir}")
        print(f"Images found: {len(split_paths)} | Readable: {len(records)} | Unreadable: {len(errors)}")
        print(f"Classes ({len(class_folders)}): {', '.join(p.name for p in class_folders)}")
        if counts:
            print("Images per class:")
            for class_name, count in counts.items():
                print(f"  - {class_name}: {count}")

        save_class_distribution(counts, output, split)

    df = pd.DataFrame(all_records)
    if not df.empty:
        df.to_csv(output / "image_metadata.csv", index=False)

    if all_errors:
        pd.DataFrame(all_errors).to_csv(output / "unreadable_images.csv", index=False)

    save_sample_grid(class_to_paths_for_samples, output, args.samples_per_class, args.seed)

    # Dataset structure (limited depth for readable report)
    structure_lines = [root.name + "/"]
    for split, split_dir in split_dirs.items():
        structure_lines.append(f"  {split_dir.name}/")
        for class_dir in list_class_folders(split_dir):
            n = len(image_files(class_dir))
            structure_lines.append(f"    {class_dir.name}/  ({n} images)")
    structure_text = "\n".join(structure_lines)
    (output / "dataset_structure.txt").write_text(structure_text, encoding="utf-8")

    # Overall properties from readable images
    if not df.empty:
        dimension_counts = df.groupby(["width", "height"]).size().sort_values(ascending=False)
        mode_counts = df["color_mode"].value_counts().to_dict()
        format_counts = df["format"].value_counts().to_dict()
        total_readable = int(len(df))
        unique_dimensions = int(df[["width", "height"]].drop_duplicates().shape[0])
        width_median = float(df["width"].median())
        height_median = float(df["height"].median())
    else:
        dimension_counts, mode_counts, format_counts = pd.Series(dtype=int), {}, {}
        total_readable, unique_dimensions, width_median, height_median = 0, 0, None, None

    class_counts_all = Counter(r["class_name"] for r in all_records)
    if class_counts_all:
        max_class = max(class_counts_all, key=class_counts_all.get)
        min_class = min(class_counts_all, key=class_counts_all.get)
        max_count, min_count = class_counts_all[max_class], class_counts_all[min_class]
        imbalance_ratio = round(max_count / min_count, 3) if min_count else None
    else:
        max_class = min_class = None
        max_count = min_count = 0
        imbalance_ratio = None

    report = {
        "dataset_name": root.name,
        "dataset_root": str(root),
        "total_images_found": sum(s["image_count_found"] for s in split_summary.values()),
        "total_readable_images": total_readable,
        "total_unreadable_images": len(all_errors),
        "number_of_classes": len(global_classes),
        "class_names": sorted(global_classes),
        "splits": split_summary,
        "image_properties": {
            "median_width": width_median,
            "median_height": height_median,
            "unique_dimensions_count": unique_dimensions,
            "most_common_dimensions": [
                {"width": int(index[0]), "height": int(index[1]), "count": int(count)}
                for index, count in dimension_counts.head(10).items()
            ],
            "color_modes": mode_counts,
            "formats": format_counts,
        },
        "class_balance": {
            "largest_class": max_class,
            "largest_class_count": int(max_count),
            "smallest_class": min_class,
            "smallest_class_count": int(min_count),
            "largest_to_smallest_ratio": imbalance_ratio,
        },
        "generated_files": [
            "dataset_summary.json",
            "image_metadata.csv",
            "dataset_structure.txt",
            "sample_images.png",
            "class_distribution_<split>.png",
            "unreadable_images.csv (only if errors exist)",
        ],
    }

    with (output / "dataset_summary.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print("\n[OVERALL EXPLORATION]")
    print(f"Total images found: {report['total_images_found']}")
    print(f"Readable images: {total_readable}")
    print(f"Unreadable images: {len(all_errors)}")
    print(f"Number of classes: {len(global_classes)}")
    print(f"Color modes: {mode_counts}")
    print(f"Image formats: {format_counts}")
    if max_class:
        print(f"Largest class: {max_class} ({max_count})")
        print(f"Smallest class: {min_class} ({min_count})")
        print(f"Class imbalance ratio (largest/smallest): {imbalance_ratio}")

    if args.tensorflow:
        create_tensorflow_datasets(split_dirs, args.image_size, args.batch_size)

    print("\nCompleted! Outputs saved to:")
    print(output)
    print("\nUse dataset_summary.json and image_metadata.csv later to populate your frontend dashboard.")


if __name__ == "__main__":
    main()
