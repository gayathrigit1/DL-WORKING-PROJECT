"""
Tree Nuts Image Classification — Data Loading & Exploration Bridge
------------------------------------------------------------------
Reuses `loading_and_exploration.py` and reads its generated reports
(`dataset_summary.json`, `image_metadata.csv`, `dataset_structure.txt`)
to provide structured, real-time dataset information for training,
evaluation, and the Flask analytics dashboard.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

import loading_and_exploration as explorer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "Tree Nuts Image Classification"
DEFAULT_EXPLORATION_DIR = BASE_DIR / "exploration_output"


def ensure_exploration_outputs(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_EXPLORATION_DIR,
    force_refresh: bool = False,
) -> None:
    """Run `loading_and_exploration.py` if exploration outputs do not exist yet."""
    summary_path = output_dir / "dataset_summary.json"
    metadata_path = output_dir / "image_metadata.csv"

    if not force_refresh and summary_path.exists() and metadata_path.exists():
        return

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    script_path = BASE_DIR / "loading_and_exploration.py"
    cmd = [
        sys.executable,
        str(script_path),
        "--data_dir",
        str(data_dir),
        "--output_dir",
        str(output_dir),
    ]
    subprocess.run(cmd, check=True)


def get_split_paths(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Path]:
    """Discover train, valid, and test directories using `loading_and_exploration.py`."""
    raw_splits = explorer.discover_splits(data_dir)
    if not raw_splits:
        raise FileNotFoundError(
            f"Could not find train/valid/test split folders inside {data_dir}"
        )
    resolved: dict[str, Path] = {}
    for raw_name, path in raw_splits.items():
        resolved.setdefault(explorer.infer_split_name(raw_name), path)
    return resolved


def load_dataset_summary(
    output_dir: Path = DEFAULT_EXPLORATION_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    """Load `dataset_summary.json` and enrich it with timestamp and computed insights."""
    ensure_exploration_outputs(data_dir=data_dir, output_dir=output_dir)
    summary_path = output_dir / "dataset_summary.json"

    with summary_path.open("r", encoding="utf-8") as f:
        summary: dict[str, Any] = json.load(f)

    mtime = datetime.fromtimestamp(summary_path.stat().st_mtime)
    summary["last_updated"] = mtime.strftime("%Y-%m-%d %H:%M:%S")
    summary["loading_status"] = "Loaded Successfully"

    # Compute additional dynamic insights from actual summary data
    splits = summary.get("splits", {})
    train_counts = splits.get("train", {}).get("class_counts", {})
    valid_counts = splits.get("valid", {}).get("class_counts", {})
    test_counts = splits.get("test", {}).get("class_counts", {})

    total_found = summary.get("total_images_found", 0)
    train_total = splits.get("train", {}).get("image_count_found", 0)
    valid_total = splits.get("valid", {}).get("image_count_found", 0)
    test_total = splits.get("test", {}).get("image_count_found", 0)

    summary["split_percentages"] = {
        "train": round((train_total / total_found) * 100, 1) if total_found else 0.0,
        "valid": round((valid_total / total_found) * 100, 1) if total_found else 0.0,
        "test": round((test_total / total_found) * 100, 1) if total_found else 0.0,
    }

    # Class-wise table combining train, valid, test, and total
    class_names = summary.get("class_names", [])
    class_overview = []
    for cls in class_names:
        tr = int(train_counts.get(cls, 0))
        va = int(valid_counts.get(cls, 0))
        te = int(test_counts.get(cls, 0))
        class_overview.append(
            {
                "class_name": cls,
                "train": tr,
                "valid": va,
                "test": te,
                "total": tr + va + te,
            }
        )
    summary["class_overview"] = class_overview

    # Determine balance status honestly from calculated ratio
    ratio = summary.get("class_balance", {}).get("largest_to_smallest_ratio")
    if ratio is not None:
        if ratio <= 1.15:
            balance_note = "Nearly balanced"
        elif ratio <= 2.0:
            balance_note = "Moderately imbalanced"
        else:
            balance_note = "Significantly imbalanced"
    else:
        balance_note = "Unknown"
    summary["class_balance"]["balance_assessment"] = balance_note

    return summary


def load_image_metadata(
    output_dir: Path = DEFAULT_EXPLORATION_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> pd.DataFrame:
    """Load `image_metadata.csv` into a pandas DataFrame."""
    ensure_exploration_outputs(data_dir=data_dir, output_dir=output_dir)
    csv_path = output_dir / "image_metadata.csv"
    return pd.read_csv(csv_path)


def get_folder_tree(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Build a structured representation of the real dataset folder hierarchy."""
    if not data_dir.exists():
        return {"name": data_dir.name, "splits": []}

    split_paths = get_split_paths(data_dir)
    ordered_keys = [k for k in ("train", "valid", "test") if k in split_paths]
    for k in split_paths:
        if k not in ordered_keys:
            ordered_keys.append(k)

    splits_tree = []
    for split_key in ordered_keys:
        split_dir = split_paths[split_key]
        class_folders = explorer.list_class_folders(split_dir)
        classes_list = []
        split_total = 0
        for cf in class_folders:
            count = len(explorer.image_files(cf))
            split_total += count
            classes_list.append({"name": cf.name, "count": count})
        splits_tree.append(
            {
                "name": split_dir.name,
                "split_key": split_key,
                "total_images": split_total,
                "classes": classes_list,
            }
        )

    return {"name": data_dir.name, "splits": splits_tree}


def get_sample_images(
    output_dir: Path = DEFAULT_EXPLORATION_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    per_class: int = 2,
    split: str = "train",
) -> list[dict[str, Any]]:
    """Return real sample image metadata entries for display in the dashboard."""
    df = load_image_metadata(output_dir=output_dir, data_dir=data_dir)
    if split and split != "all":
        df = df[df["split"] == split]

    samples: list[dict[str, Any]] = []
    for class_name, group in df.groupby("class_name"):
        picked = group.head(per_class)
        for _, row in picked.iterrows():
            file_path = Path(str(row["file_path"]))
            try:
                rel_path = file_path.relative_to(data_dir).as_posix()
            except ValueError:
                rel_path = f"{row['split']}/{class_name}/{row['file_name']}"

            samples.append(
                {
                    "class_name": str(class_name),
                    "file_name": str(row["file_name"]),
                    "split": str(row["split"]),
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "color_mode": str(row["color_mode"]),
                    "format": str(row["format"]),
                    "file_size_kb": float(row["file_size_kb"]),
                    "image_url": f"/dataset-image/{rel_path}",
                }
            )
    return samples


if __name__ == "__main__":
    summary = load_dataset_summary()
    print(f"Dataset: {summary['dataset_name']}")
    print(f"Status: {summary['loading_status']} | Last Updated: {summary['last_updated']}")
    print(f"Total Images: {summary['total_images_found']} | Classes: {summary['number_of_classes']}")
    print(f"Class Balance: {summary['class_balance']['balance_assessment']} "
          f"(ratio={summary['class_balance']['largest_to_smallest_ratio']})")
    tree = get_folder_tree()
    print(f"Folder tree root: {tree['name']} with {len(tree['splits'])} splits")
    samples = get_sample_images(per_class=1)
    print(f"Sample images fetched: {len(samples)}")

