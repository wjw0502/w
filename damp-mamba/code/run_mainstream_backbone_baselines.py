"""Evaluate mainstream ImageNet-pretrained backbones with the same ProtoNet protocol.

This script is deliberately evaluation-only.  It supplies external CNN and
Transformer baselines for the DAMP-Mamba main table; DAMP-Mamba's internal
ablation remains in run_damp_mamba.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

# timm uses Hugging Face Hub for these checkpoints.  Set this before importing
# timm/huggingface_hub, whose endpoint constants are initialized at import time.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import timm
from datasets import Dataset as HFDataset
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from tqdm import tqdm


MODEL_LABELS = {
    "resnet50": "ResNet-50 + ProtoNet",
    "swin_t": "Swin-T + ProtoNet",
    "convnext_tiny": "ConvNeXt-T + ProtoNet",
    "vit_b16": "ViT-B/16 + ProtoNet",
}


class IndexedImages(Dataset):
    def __init__(self, dataset: HFDataset, indices: Sequence[int], transform):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = int(self.indices[position])
        row = self.dataset[index]
        return self.transform(row["image"].convert("RGB")), int(row["label"])


class FullWaySampler:
    """Same full-way task generator used by the DAMP evaluation."""

    def __init__(self, labels: Sequence[int], class_ids: Sequence[int], seed: int):
        self.labels = np.asarray(labels)
        self.class_ids = [int(value) for value in class_ids]
        self.pools = {
            class_id: np.flatnonzero(self.labels == class_id)
            for class_id in self.class_ids
        }
        self.rng = np.random.default_rng(seed)

    def sample(self, shot: int, queries: int):
        support, query = [], []
        for class_id in self.class_ids:
            pool = self.pools[class_id]
            if len(pool) < shot + queries:
                raise ValueError(
                    f"class {class_id} has {len(pool)} images, needs {shot + queries}"
                )
            selected = self.rng.choice(pool, shot + queries, replace=False)
            support.append(selected[:shot])
            query.append(selected[shot:])
        return np.stack(support), np.stack(query)


def transform_for_backbone(input_size: int):
    return Compose([
        Resize((input_size, input_size), antialias=True),
        ToTensor(),
        Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


TIMM_MODELS = {
    "resnet50": "resnet50.a1_in1k",
    "swin_t": "swin_tiny_patch4_window7_224.ms_in1k",
    "convnext_tiny": "convnext_tiny.fb_in1k",
    "vit_b16": "vit_base_patch16_224.augreg_in1k",
}


def build_backbone(name: str):
    """Load a feature-only ImageNet-1K backbone through Hugging Face Hub.

    timm resolves these pretrained checkpoints from the Hub.  Thus HF_ENDPOINT
    can use a regional mirror without changing source code or model semantics.
    """
    return timm.create_model(TIMM_MODELS[name], pretrained=True, num_classes=0).eval()


@torch.inference_mode()
def extract_features(
    model: nn.Module,
    dataset: HFDataset,
    indices: Sequence[int],
    transform,
    device: torch.device,
    batch_size: int,
    workers: int,
    cache_path: Path,
):
    if cache_path.exists():
        cache = np.load(cache_path)
        return torch.from_numpy(cache["features"]), cache["labels"]
    loader = DataLoader(
        IndexedImages(dataset, indices, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    features, labels = [], []
    for images, target in tqdm(loader, desc=f"Caching {cache_path.stem}"):
        value = model(images.to(device, non_blocking=True))
        features.append(F.normalize(value.float(), dim=-1).cpu().half())
        labels.append(target.numpy())
    features = torch.cat(features)
    labels = np.concatenate(labels)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, features=features.numpy(), labels=labels)
    return features, labels


@torch.inference_mode()
def evaluate_protonet(
    features: torch.Tensor,
    labels: np.ndarray,
    class_ids: Sequence[int],
    shots: Sequence[int],
    episodes: int,
    queries: int,
    seed: int,
    device: torch.device,
):
    rows = []
    # Keep one RNG stream over all shot settings. This reproduces the task
    # ordering used by run_damp_mamba.py when its seed is 2026 (test seed 2028).
    sampler = FullWaySampler(labels, class_ids, seed)
    for shot in shots:
        values, all_targets, all_predictions = [], [], []
        for _ in tqdm(range(episodes), desc=f"ProtoNet {shot}-shot"):
            support_indices, query_indices = sampler.sample(shot, queries)
            support = features.index_select(
                0, torch.as_tensor(support_indices.reshape(-1), dtype=torch.long)
            ).float().to(device).reshape(len(class_ids), shot, -1)
            query = features.index_select(
                0, torch.as_tensor(query_indices.reshape(-1), dtype=torch.long)
            ).float().to(device)
            prototypes = F.normalize(support.mean(dim=1), dim=-1)
            prediction = (F.normalize(query, dim=-1) @ prototypes.T).argmax(dim=1).cpu().numpy()
            target = np.repeat(np.arange(len(class_ids)), queries)
            values.append(accuracy_score(target, prediction))
            all_targets.append(target)
            all_predictions.append(prediction)
        values = np.asarray(values)
        rows.append({
            "shot": int(shot),
            "ways": len(class_ids),
            "episodes": int(episodes),
            "accuracy": float(values.mean()),
            "accuracy_ci95": float(1.96 * values.std(ddof=1) / math.sqrt(episodes)),
            "macro_f1": float(
                f1_score(
                    np.concatenate(all_targets), np.concatenate(all_predictions),
                    average="macro", zero_division=0,
                )
            ),
        })
    return rows


def write_csv(path: Path, rows: Sequence[Dict]):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/AQUA20")
    parser.add_argument("--output", default="results/aqua20_mainstream_baselines")
    parser.add_argument(
        "--models", default="resnet50,swin_t,convnext_tiny,vit_b16",
        help="comma-separated: " + ",".join(MODEL_LABELS),
    )
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--queries", type=int, default=5)
    parser.add_argument("--shots", default="1,3,5")
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--hf-endpoint", default="https://hf-mirror.com",
        help="Hugging Face endpoint for pretrained checkpoints; use https://huggingface.co outside China",
    )
    args = parser.parse_args()

    if args.hf_endpoint != os.environ["HF_ENDPOINT"]:
        print(
            f"Notice: using endpoint {os.environ['HF_ENDPOINT']} (set HF_ENDPOINT in the shell "
            "before launching to override it)."
        )
    print(f"Pretrained-weight endpoint: {os.environ['HF_ENDPOINT']}")

    model_names = [value.strip() for value in args.models.split(",") if value.strip()]
    unknown = [value for value in model_names if value not in MODEL_LABELS]
    if unknown:
        parser.error(f"unknown models: {unknown}")
    shots = [int(value.strip()) for value in args.shots.split(",")]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)
    dataset = load_dataset("parquet", data_files={
        "train": str(data / "train-00000-of-00001.parquet"),
        "test": str(data / "test-00000-of-00001.parquet"),
    })
    class_names = list(dataset["test"].features["label"].names)
    test_indices = np.arange(len(dataset["test"]), dtype=np.int64)
    transform = transform_for_backbone(args.input_size)
    all_rows = []
    for name in model_names:
        print(f"Loading {MODEL_LABELS[name]}")
        model = build_backbone(name).to(device)
        features, labels = extract_features(
            model, dataset["test"], test_indices, transform, device,
            args.batch_size, args.workers, output / "cache" / f"{name}_test.npz",
        )
        rows = evaluate_protonet(
            features, labels, list(range(len(class_names))), shots,
            args.episodes, args.queries, args.seed, device,
        )
        for row in rows:
            row["method"] = MODEL_LABELS[name]
        all_rows.extend(rows)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    all_rows = sorted(all_rows, key=lambda row: (row["shot"], row["method"]))
    write_csv(output / "mainstream_baseline_results.csv", all_rows)
    (output / "protocol.json").write_text(json.dumps({
        **vars(args),
        "class_names": class_names,
        "dataset_split": "official AQUA20 test",
        "protocol": "20-way same-class few-label episodic recognition",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    x = np.arange(len(shots))
    width = 0.8 / len(model_names)
    for index, name in enumerate(model_names):
        method = MODEL_LABELS[name]
        selected = [next(row for row in all_rows if row["method"] == method and row["shot"] == shot) for shot in shots]
        ax.bar(
            x + (index - (len(model_names) - 1) / 2) * width,
            [100 * row["accuracy"] for row in selected], width,
            yerr=[100 * row["accuracy_ci95"] for row in selected],
            capsize=2, label=method,
        )
    ax.set_xticks(x, [f"{shot}-shot" for shot in shots])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Mainstream backbone comparison on AQUA20")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "mainstream_baseline_comparison.png", dpi=300)
    plt.close(fig)

    for row in all_rows:
        print(
            f"{row['method']:26s} {row['shot']}-shot "
            f"acc={100*row['accuracy']:.2f}±{100*row['accuracy_ci95']:.2f} "
            f"macro-F1={100*row['macro_f1']:.2f}"
        )


if __name__ == "__main__":
    main()
