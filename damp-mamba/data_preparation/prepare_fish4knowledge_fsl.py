"""Prepare the Fish4Knowledge species folder for the DAMP-Mamba pipeline.

The downloaded archive contains one folder per species but no official
train/test parquet files.  This utility keeps classes with at least
``--min-images`` images, performs a deterministic per-class 4:1 split, and
writes the same parquet schema used by ``run_damp_mamba.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from datasets import ClassLabel, Dataset, Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        required=True,
        help="Directory containing the extracted fish_image species folders",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output directory for train/test parquet files",
    )
    parser.add_argument("--min-images", type=int, default=50)
    parser.add_argument("--test-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def find_species_root(source: Path) -> Path:
    """Accept either fish_image/ or its parent extracted directory."""
    candidates = [source, source / "fish_image"]
    for candidate in candidates:
        if candidate.is_dir():
            class_dirs = [p for p in candidate.iterdir() if p.is_dir()]
            if class_dirs:
                return candidate
    raise FileNotFoundError(
        f"Could not find species folders below {source}. "
        "Pass the directory containing fish_image or fish_image itself."
    )


def image_files(directory: Path) -> list[Path]:
    return sorted(
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def main() -> None:
    args = parse_args()
    if not 0.0 < args.test_ratio < 1.0:
        raise ValueError("--test-ratio must be between 0 and 1")
    if args.min_images < 20:
        raise ValueError(
            "--min-images must be at least 20 for 5-shot + 5-query episodes"
        )

    source = find_species_root(Path(args.source).expanduser().resolve())
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    discovered: dict[str, list[Path]] = {}
    for class_dir in sorted(p for p in source.iterdir() if p.is_dir()):
        files = image_files(class_dir)
        if files:
            discovered[class_dir.name] = files

    kept = {
        name: files
        for name, files in discovered.items()
        if len(files) >= args.min_images
    }
    if len(kept) < 5:
        raise RuntimeError(
            f"Only {len(kept)} classes meet --min-images={args.min_images}; "
            "at least five are required for 5-way episodes."
        )

    classes = sorted(kept)
    train_paths: list[str] = []
    train_labels: list[int] = []
    test_paths: list[str] = []
    test_labels: list[int] = []
    split_counts: dict[str, dict[str, int]] = {}

    for label, class_name in enumerate(classes):
        files = list(kept[class_name])
        random.Random(args.seed + label).shuffle(files)
        test_count = max(10, int(math.floor(len(files) * args.test_ratio)))
        test_count = min(test_count, len(files) - 10)
        test = files[:test_count]
        train = files[test_count:]
        if len(train) < 10 or len(test) < 10:
            raise RuntimeError(
                f"Class {class_name!r} has {len(files)} images, which cannot "
                "support 5-shot + 5-query in both splits."
            )
        train_paths.extend(str(p) for p in train)
        train_labels.extend([label] * len(train))
        test_paths.extend(str(p) for p in test)
        test_labels.extend([label] * len(test))
        split_counts[class_name] = {
            "total": len(files),
            "train": len(train),
            "test": len(test),
        }

    def make_dataset(paths: list[str], labels: list[int]) -> Dataset:
        dataset = Dataset.from_dict({"image": paths, "label": labels})
        dataset = dataset.cast_column("image", Image())
        dataset = dataset.cast_column("label", ClassLabel(names=classes))
        return dataset

    make_dataset(train_paths, train_labels).to_parquet(
        str(output / "train-00000-of-00001.parquet")
    )
    make_dataset(test_paths, test_labels).to_parquet(
        str(output / "test-00000-of-00001.parquet")
    )
    metadata = {
        "source": str(source),
        "seed": args.seed,
        "test_ratio": args.test_ratio,
        "min_images": args.min_images,
        "num_classes": len(classes),
        "classes": classes,
        "split_counts": split_counts,
    }
    (output / "split_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"source={source}")
    print(f"classes_kept={len(classes)}")
    print(f"train_images={len(train_paths)}")
    print(f"test_images={len(test_paths)}")
    print(f"output={output}")
    for name in classes:
        counts = split_counts[name]
        print(
            f"{name}: total={counts['total']} "
            f"train={counts['train']} test={counts['test']}"
        )


if __name__ == "__main__":
    main()
