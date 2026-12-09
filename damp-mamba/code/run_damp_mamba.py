"""Train and evaluate DAMP-Mamba on AQUA20 parquet files.

The script freezes the ImageNet-pretrained MambaVision-T backbone and trains a
small multi-scale adapter with category-competitive prototypes.  The default
protocol learns the adapter on the official train images and evaluates
few-label episodes on the official test images.  Use disjoint class lists when
the paper needs a strict novel-class few-shot protocol.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import Dataset as HFDataset
from datasets import load_dataset
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from tqdm import tqdm
from transformers import AutoModel

from damp_mamba_model import (
    DAMPPrototypeClassifier,
    MultiScaleDAMPHead,
    prototype_consistency_loss,
    prototype_separation_loss,
    raw_protonet_scores,
)


METHODS = ("Raw-ProtoNet", "Adapter-ProtoNet", "DAMP-Mamba")


@dataclass
class Episode:
    class_ids: List[int]
    support_indices: np.ndarray
    query_indices: np.ndarray


@dataclass
class FeatureBank:
    raw_global: Tensor
    adapted_global: Tensor
    tokens: Tensor
    labels: np.ndarray
    dataset_indices: np.ndarray


class IndexedImages(Dataset):
    def __init__(self, dataset: HFDataset, indices: Sequence[int], transform):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        dataset_index = int(self.indices[position])
        row = self.dataset[dataset_index]
        image = row["image"].convert("RGB")
        return self.transform(image), int(row["label"]), dataset_index


class EpisodeSampler:
    def __init__(
        self,
        labels: Sequence[int],
        indices: Sequence[int],
        class_ids: Sequence[int],
        seed: int,
    ):
        labels = np.asarray(labels)
        indices = np.asarray(indices, dtype=np.int64)
        self.class_ids = [int(value) for value in class_ids]
        self.pools = {
            class_id: indices[labels[indices] == class_id]
            for class_id in self.class_ids
        }
        missing = [class_id for class_id, pool in self.pools.items() if len(pool) == 0]
        if missing:
            raise ValueError(f"classes have no images in this split: {missing}")
        self.rng = np.random.default_rng(seed)

    def sample(self, ways: int, shot: int, queries: int) -> Episode:
        if ways <= 0 or ways > len(self.class_ids):
            ways = len(self.class_ids)
        if ways == len(self.class_ids):
            # Keep a stable class order so aggregated full-way confusion matrices
            # retain the correct semantic row and column labels.
            selected_classes = list(self.class_ids)
        else:
            selected_classes = self.rng.choice(
                self.class_ids, ways, replace=False
            ).tolist()
        supports, query_sets = [], []
        for class_id in selected_classes:
            pool = self.pools[class_id]
            required = shot + queries
            if len(pool) < required:
                raise ValueError(
                    f"class {class_id} has {len(pool)} images but episode needs {required}"
                )
            chosen = self.rng.choice(pool, required, replace=False)
            supports.append(chosen[:shot])
            query_sets.append(chosen[shot:])
        return Episode(
            class_ids=[int(value) for value in selected_classes],
            support_indices=np.stack(supports),
            query_indices=np.stack(query_sets),
        )


class BankEpisodeSampler:
    def __init__(self, labels: np.ndarray, class_ids: Sequence[int], seed: int):
        self.labels = np.asarray(labels)
        self.indices = np.arange(len(labels), dtype=np.int64)
        self.delegate = EpisodeSampler(
            self.labels, self.indices, class_ids=class_ids, seed=seed
        )

    def sample(self, ways: int, shot: int, queries: int) -> Episode:
        return self.delegate.sample(ways, shot, queries)


def build_transform(size: int):
    return Compose([
        Resize((size, size), antialias=True),
        ToTensor(),
        Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


def underwater_degrade(image: Image.Image, rng: random.Random) -> Image.Image:
    """Moderate stochastic color attenuation, contrast loss, and blur."""
    image = image.convert("RGB")
    array = np.asarray(image, dtype=np.float32).copy()
    red_scale = rng.uniform(0.50, 0.85)
    green_scale = rng.uniform(0.82, 1.00)
    blue_scale = rng.uniform(1.00, 1.12)
    array[..., 0] *= red_scale
    array[..., 1] *= green_scale
    array[..., 2] *= blue_scale
    image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.60, 0.92))
    image = ImageEnhance.Color(image).enhance(rng.uniform(0.72, 0.98))
    if rng.random() < 0.75:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 1.25)))
    return image


def parse_int_list(text: str) -> List[int]:
    values = sorted({int(value.strip()) for value in text.split(",") if value.strip()})
    if not values:
        raise argparse.ArgumentTypeError("list cannot be empty")
    return values


def parse_class_spec(text: str, names: Sequence[str]) -> List[int]:
    if text.strip().lower() == "all":
        return list(range(len(names)))
    lookup = {name.lower(): index for index, name in enumerate(names)}
    values = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        if token.lstrip("-").isdigit():
            value = int(token)
        else:
            if token.lower() not in lookup:
                raise ValueError(f"unknown class name: {token}")
            value = lookup[token.lower()]
        if value < 0 or value >= len(names):
            raise ValueError(f"class id {value} is outside 0..{len(names)-1}")
        values.append(value)
    values = sorted(set(values))
    if not values:
        raise ValueError("class specification selected no classes")
    return values


def stratified_development_split(
    labels: Sequence[int],
    class_ids: Sequence[int],
    fraction: float,
    seed: int,
    minimum_development: int,
) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train_indices, development_indices = [], []
    for class_id in class_ids:
        pool = np.flatnonzero(labels == class_id)
        rng.shuffle(pool)
        development_count = max(minimum_development, int(round(len(pool) * fraction)))
        development_count = min(development_count, max(1, len(pool) // 3))
        if len(pool) - development_count < minimum_development:
            raise ValueError(
                f"class {class_id} has too few train images for a development holdout"
            )
        development_indices.extend(pool[:development_count].tolist())
        train_indices.extend(pool[development_count:].tolist())
    return (
        np.asarray(sorted(train_indices), dtype=np.int64),
        np.asarray(sorted(development_indices), dtype=np.int64),
    )


def load_image_batch(
    dataset: HFDataset,
    indices: np.ndarray,
    transform,
    device: torch.device,
    degraded: bool = False,
    rng: Optional[random.Random] = None,
) -> Tensor:
    images = []
    for index in indices.reshape(-1):
        image = dataset[int(index)]["image"].convert("RGB")
        if degraded:
            if rng is None:
                raise ValueError("degraded batches require a random generator")
            image = underwater_degrade(image, rng)
        images.append(transform(image))
    return torch.stack(images).to(device, non_blocking=True)


def frozen_backbone_forward(backbone: nn.Module, images: Tensor):
    with torch.no_grad():
        output = backbone(images)
        pooled = output[0].detach()
        features = [feature.detach() for feature in output[1]]
    return pooled, features


def encode_episode(
    backbone: nn.Module,
    head: MultiScaleDAMPHead,
    images: Tensor,
    ways: int,
    per_class: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    pooled, features = frozen_backbone_forward(backbone, images)
    adapted_global, tokens = head(pooled, features)
    return (
        F.normalize(pooled.float(), dim=-1).reshape(ways, per_class, -1),
        adapted_global.reshape(ways, per_class, -1),
        tokens.reshape(ways, per_class, tokens.shape[1], tokens.shape[2]),
    )


def train_one_episode(
    backbone: nn.Module,
    head: MultiScaleDAMPHead,
    classifier: DAMPPrototypeClassifier,
    dataset: HFDataset,
    episode: Episode,
    transform,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    degradation_rng: random.Random,
    consistency_weight: float,
    separation_weight: float,
    separation_margin: float,
) -> Dict[str, float]:
    head.train()
    classifier.train()
    ways, shot = episode.support_indices.shape
    queries = episode.query_indices.shape[1]
    combined = np.concatenate([episode.support_indices, episode.query_indices], axis=1)
    targets = torch.arange(ways, device=device).repeat_interleave(queries)

    original_images = load_image_batch(dataset, combined, transform, device)
    _, original_global, original_tokens = encode_episode(
        backbone, head, original_images, ways, shot + queries
    )
    original_support = classifier.build_prototypes(
        original_global[:, :shot], original_tokens[:, :shot]
    )
    original_query_global = original_global[:, shot:].reshape(ways * queries, -1)
    original_query_tokens = original_tokens[:, shot:].reshape(
        ways * queries, original_tokens.shape[2], original_tokens.shape[3]
    )
    original_scores, _ = classifier.score_queries(
        original_query_global, original_query_tokens, original_support
    )

    degraded_images = load_image_batch(
        dataset,
        combined,
        transform,
        device,
        degraded=True,
        rng=degradation_rng,
    )
    _, degraded_global, degraded_tokens = encode_episode(
        backbone, head, degraded_images, ways, shot + queries
    )
    degraded_support = classifier.build_prototypes(
        degraded_global[:, :shot], degraded_tokens[:, :shot]
    )
    degraded_query_global = degraded_global[:, shot:].reshape(ways * queries, -1)
    degraded_query_tokens = degraded_tokens[:, shot:].reshape(
        ways * queries, degraded_tokens.shape[2], degraded_tokens.shape[3]
    )
    degraded_scores, _ = classifier.score_queries(
        degraded_query_global, degraded_query_tokens, degraded_support
    )

    classification_loss = 0.5 * (
        F.cross_entropy(original_scores, targets)
        + F.cross_entropy(degraded_scores, targets)
    )
    consistency_loss = prototype_consistency_loss(original_support, degraded_support)
    separation_loss = 0.5 * (
        prototype_separation_loss(original_support.prototypes, separation_margin)
        + prototype_separation_loss(degraded_support.prototypes, separation_margin)
    )
    loss = (
        classification_loss
        + consistency_weight * consistency_loss
        + separation_weight * separation_loss
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        list(head.parameters()) + list(classifier.parameters()), max_norm=5.0
    )
    optimizer.step()
    accuracy = (original_scores.argmax(dim=1) == targets).float().mean()
    return {
        "loss": float(loss.detach().cpu()),
        "classification_loss": float(classification_loss.detach().cpu()),
        "consistency_loss": float(consistency_loss.detach().cpu()),
        "separation_loss": float(separation_loss.detach().cpu()),
        "train_accuracy": float(accuracy.detach().cpu()),
    }


@torch.inference_mode()
def evaluate_online(
    backbone: nn.Module,
    head: MultiScaleDAMPHead,
    classifier: DAMPPrototypeClassifier,
    dataset: HFDataset,
    sampler: EpisodeSampler,
    transform,
    device: torch.device,
    episodes: int,
    ways: int,
    shot: int,
    queries: int,
) -> float:
    head.eval()
    classifier.eval()
    values = []
    for _ in range(episodes):
        episode = sampler.sample(ways, shot, queries)
        combined = np.concatenate([episode.support_indices, episode.query_indices], axis=1)
        images = load_image_batch(dataset, combined, transform, device)
        _, adapted_global, tokens = encode_episode(
            backbone, head, images, len(episode.class_ids), shot + queries
        )
        prototypes = classifier.build_prototypes(
            adapted_global[:, :shot], tokens[:, :shot]
        )
        scores, _ = classifier.score_queries(
            adapted_global[:, shot:].reshape(len(episode.class_ids) * queries, -1),
            tokens[:, shot:].reshape(
                len(episode.class_ids) * queries, tokens.shape[2], tokens.shape[3]
            ),
            prototypes,
        )
        targets = torch.arange(len(episode.class_ids), device=device).repeat_interleave(queries)
        values.append(float((scores.argmax(1) == targets).float().mean().cpu()))
    return float(np.mean(values))


def state_fingerprint(head: nn.Module, classifier: nn.Module) -> str:
    digest = hashlib.sha1()
    for module in (head, classifier):
        for name, tensor in sorted(module.state_dict().items()):
            digest.update(name.encode("utf-8"))
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def extract_feature_bank(
    backbone: nn.Module,
    head: MultiScaleDAMPHead,
    dataset: HFDataset,
    indices: Sequence[int],
    transform,
    device: torch.device,
    batch_size: int,
    workers: int,
    cache_path: Path,
    fingerprint: str,
) -> FeatureBank:
    if cache_path.exists():
        cached = np.load(cache_path)
        cached_fingerprint = str(cached["fingerprint"].item())
        if cached_fingerprint == fingerprint:
            return FeatureBank(
                raw_global=torch.from_numpy(cached["raw_global"]),
                adapted_global=torch.from_numpy(cached["adapted_global"]),
                tokens=torch.from_numpy(cached["tokens"]),
                labels=cached["labels"],
                dataset_indices=cached["dataset_indices"],
            )
        print("Feature cache belongs to a different checkpoint; rebuilding it.")

    head.eval()
    loader = DataLoader(
        IndexedImages(dataset, indices, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    raw_values, global_values, token_values, labels, dataset_indices = [], [], [], [], []
    for images, target, index in tqdm(loader, desc="Caching trained DAMP features"):
        images = images.to(device, non_blocking=True)
        pooled, features = frozen_backbone_forward(backbone, images)
        adapted_global, tokens = head(pooled, features)
        raw_values.append(F.normalize(pooled.float(), dim=-1).cpu().half())
        global_values.append(adapted_global.cpu().half())
        token_values.append(tokens.cpu().half())
        labels.append(target.numpy())
        dataset_indices.append(index.numpy())
    bank = FeatureBank(
        raw_global=torch.cat(raw_values),
        adapted_global=torch.cat(global_values),
        tokens=torch.cat(token_values),
        labels=np.concatenate(labels),
        dataset_indices=np.concatenate(dataset_indices),
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        fingerprint=np.asarray(fingerprint),
        raw_global=bank.raw_global.numpy(),
        adapted_global=bank.adapted_global.numpy(),
        tokens=bank.tokens.numpy(),
        labels=bank.labels,
        dataset_indices=bank.dataset_indices,
    )
    return bank


def gather_bank(tensor: Tensor, indices: np.ndarray, device: torch.device) -> Tensor:
    index = torch.as_tensor(indices.reshape(-1), dtype=torch.long)
    selected = tensor.index_select(0, index).float().to(device, non_blocking=True)
    return selected


@torch.inference_mode()
def evaluate_feature_bank(
    bank: FeatureBank,
    classifier: DAMPPrototypeClassifier,
    class_ids: Sequence[int],
    shots: Sequence[int],
    episodes: int,
    queries: int,
    ways: int,
    seed: int,
    device: torch.device,
):
    classifier.eval()
    sampler = BankEpisodeSampler(bank.labels, class_ids, seed)
    rows, paired_rows, matrices = [], [], {}
    actual_ways = len(class_ids) if ways <= 0 else ways
    for shot in shots:
        tasks = [sampler.sample(actual_ways, shot, queries) for _ in range(episodes)]
        per_method: Dict[str, List[float]] = {name: [] for name in METHODS}
        matrices_for_shot = {
            name: np.zeros((actual_ways, actual_ways), dtype=np.int64)
            for name in METHODS
        }
        for episode in tqdm(tasks, desc=f"Evaluating {actual_ways}-way {shot}-shot"):
            support_positions = episode.support_indices
            query_positions = episode.query_indices
            query_targets = np.repeat(np.arange(actual_ways), queries)

            raw_support = gather_bank(bank.raw_global, support_positions, device).reshape(
                actual_ways, shot, -1
            )
            raw_query = gather_bank(bank.raw_global, query_positions, device)
            raw_scores = raw_protonet_scores(raw_support, raw_query)

            adapted_support = gather_bank(
                bank.adapted_global, support_positions, device
            ).reshape(actual_ways, shot, -1)
            adapted_query = gather_bank(bank.adapted_global, query_positions, device)
            adapted_scores = raw_protonet_scores(adapted_support, adapted_query)

            support_tokens = gather_bank(bank.tokens, support_positions, device).reshape(
                actual_ways, shot, bank.tokens.shape[1], bank.tokens.shape[2]
            )
            query_tokens = gather_bank(bank.tokens, query_positions, device)
            prototype_output = classifier.build_prototypes(
                adapted_support, support_tokens
            )
            damp_scores, _ = classifier.score_queries(
                adapted_query, query_tokens, prototype_output
            )
            score_map = {
                "Raw-ProtoNet": raw_scores,
                "Adapter-ProtoNet": adapted_scores,
                "DAMP-Mamba": damp_scores,
            }
            for method, scores in score_map.items():
                prediction = scores.argmax(dim=1).cpu().numpy()
                per_method[method].append(accuracy_score(query_targets, prediction))
                matrices_for_shot[method] += confusion_matrix(
                    query_targets, prediction, labels=np.arange(actual_ways)
                )

        for method in METHODS:
            values = np.asarray(per_method[method], dtype=np.float64)
            matrix = matrices_for_shot[method]
            total_targets = np.repeat(np.arange(actual_ways), matrix.sum(axis=1))
            total_predictions = np.concatenate([
                np.repeat(np.arange(actual_ways), matrix[row])
                for row in range(actual_ways)
            ])
            rows.append({
                "method": method,
                "ways": actual_ways,
                "shot": shot,
                "queries_per_class": queries,
                "episodes": episodes,
                "accuracy": float(values.mean()),
                "accuracy_ci95": float(1.96 * values.std(ddof=1) / math.sqrt(episodes)),
                "macro_f1": float(
                    f1_score(total_targets, total_predictions, average="macro", zero_division=0)
                ),
            })
            matrices[(method, shot)] = matrix
        damp_values = np.asarray(per_method["DAMP-Mamba"])
        for baseline in ("Raw-ProtoNet", "Adapter-ProtoNet"):
            delta = damp_values - np.asarray(per_method[baseline])
            paired_rows.append({
                "comparison": f"DAMP-Mamba - {baseline}",
                "ways": actual_ways,
                "shot": shot,
                "episodes": episodes,
                "mean_accuracy_delta": float(delta.mean()),
                "delta_ci95": float(1.96 * delta.std(ddof=1) / math.sqrt(episodes)),
            })
    return rows, paired_rows, matrices


def write_csv(path: Path, rows: Sequence[Mapping]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_plots(
    output: Path,
    rows: Sequence[Mapping],
    paired_rows: Sequence[Mapping],
    matrices: Mapping,
    class_names: Sequence[str],
    eval_class_ids: Sequence[int],
    eval_ways: int,
):
    methods = list(METHODS)
    shots = sorted({int(row["shot"]) for row in rows})
    x = np.arange(len(shots))
    width = 0.24
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for index, method in enumerate(methods):
        selected = [
            next(row for row in rows if row["method"] == method and row["shot"] == shot)
            for shot in shots
        ]
        ax.bar(
            x + (index - 1) * width,
            [100 * row["accuracy"] for row in selected],
            width,
            yerr=[100 * row["accuracy_ci95"] for row in selected],
            capsize=3,
            label=method,
        )
    ax.set_xticks(x, [f"{shot}-shot" for shot in shots])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"{eval_ways}-way AQUA20 evaluation")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "damp_accuracy_comparison.png", dpi=300)
    plt.close(fig)

    selected_delta = [
        row for row in paired_rows if row["comparison"] == "DAMP-Mamba - Raw-ProtoNet"
    ]
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    values = [100 * row["mean_accuracy_delta"] for row in selected_delta]
    errors = [100 * row["delta_ci95"] for row in selected_delta]
    ax.bar(
        range(len(values)), values, yerr=errors, capsize=4,
        color=["#238b45" if value >= 0 else "#cb181d" for value in values],
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(shots)), [f"{shot}-shot" for shot in shots])
    ax.set_ylabel("Paired accuracy delta (points)")
    ax.set_title("DAMP-Mamba minus Raw-ProtoNet")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "damp_paired_delta.png", dpi=300)
    plt.close(fig)

    if eval_ways == len(eval_class_ids):
        shot = max(shots)
        matrix = matrices[("DAMP-Mamba", shot)]
        normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        names = [class_names[class_id] for class_id in eval_class_ids]
        np.savetxt(output / "damp_confusion_matrix.csv", normalized, delimiter=",")
        side = max(6.5, len(names) * 0.42)
        fig, ax = plt.subplots(figsize=(side, side * 0.86))
        image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=55, ha="right", fontsize=7)
        ax.set_yticks(range(len(names)), names, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"DAMP-Mamba {shot}-shot confusion matrix")
        fig.colorbar(image, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(output / "damp_confusion_matrix.png", dpi=300)
        plt.close(fig)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/AQUA20")
    parser.add_argument("--output", default="results/aqua20_damp_mamba")
    parser.add_argument("--model", default="nvidia/MambaVision-T-1K")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--stage-channels", type=parse_int_list, default=parse_int_list("160,320,640"))
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--adapter-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument(
        "--no-residual-adapters", action="store_true",
        help="bypass both residual bottleneck adapters while retaining projections and fusion",
    )

    parser.add_argument("--train-classes", default="all")
    parser.add_argument("--eval-classes", default="all")
    parser.add_argument("--train-ways", type=int, default=5)
    parser.add_argument("--train-shots", type=parse_int_list, default=parse_int_list("1,3,5"))
    parser.add_argument("--train-queries", type=int, default=3)
    parser.add_argument("--train-episodes", type=int, default=1200)
    parser.add_argument("--development-fraction", type=float, default=0.20)
    parser.add_argument("--development-every", type=int, default=100)
    parser.add_argument("--development-episodes", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--consistency-weight", type=float, default=0.20)
    parser.add_argument("--separation-weight", type=float, default=0.10)
    parser.add_argument("--separation-margin", type=float, default=0.25)

    parser.add_argument("--foreground-fraction", type=float, default=0.25)
    parser.add_argument("--query-fraction", type=float, default=0.20)
    parser.add_argument("--token-temperature", type=float, default=0.12)
    parser.add_argument("--background-weight", type=float, default=0.15)
    parser.add_argument(
        "--no-competitive-selection", action="store_true",
        help="rank support tokens by own-class affinity without subtracting the strongest rival",
    )
    parser.add_argument(
        "--score-mode", choices=("fusion", "global", "local"), default="fusion",
        help="use fused global/local scoring, the initial global prototype only, or local scoring only",
    )

    parser.add_argument("--eval-ways", type=int, default=0, help="0 means all eval classes")
    parser.add_argument("--eval-shots", type=parse_int_list, default=parse_int_list("1,3,5"))
    parser.add_argument("--eval-queries", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", default=None)
    return parser


def main():
    parser = build_argument_parser()
    args = parser.parse_args()
    if len(args.stage_channels) != 3:
        parser.error("--stage-channels must contain exactly three values")
    if args.train_ways < 2:
        parser.error("--train-ways must be at least 2")
    if args.development_every <= 0:
        parser.error("--development-every must be positive")
    if not 0 < args.development_fraction < 0.5:
        parser.error("--development-fraction must lie in (0, 0.5)")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data)
    dataset = load_dataset("parquet", data_files={
        "train": str(data_root / "train-00000-of-00001.parquet"),
        "test": str(data_root / "test-00000-of-00001.parquet"),
    })
    class_names = list(dataset["train"].features["label"].names)
    train_class_ids = parse_class_spec(args.train_classes, class_names)
    eval_class_ids = parse_class_spec(args.eval_classes, class_names)
    if args.train_ways > len(train_class_ids):
        parser.error("--train-ways exceeds the number of selected train classes")
    actual_eval_ways = len(eval_class_ids) if args.eval_ways <= 0 else args.eval_ways
    if actual_eval_ways > len(eval_class_ids) or actual_eval_ways < 2:
        parser.error("--eval-ways must be 0 or between 2 and the number of eval classes")

    protocol = (
        "novel-class few-shot"
        if set(train_class_ids).isdisjoint(eval_class_ids)
        else "same-class few-label episodic recognition"
    )
    print(f"Protocol: {protocol}")
    if protocol.startswith("same-class"):
        print(
            "Notice: train and evaluation classes overlap. Describe this as few-label "
            "recognition rather than novel-class generalization."
        )

    train_labels = np.asarray(dataset["train"]["label"])
    minimum_dev = max(max(args.train_shots), args.train_queries) + 2
    train_indices, development_indices = stratified_development_split(
        train_labels,
        train_class_ids,
        args.development_fraction,
        args.seed,
        minimum_development=minimum_dev,
    )
    train_sampler = EpisodeSampler(
        train_labels, train_indices, train_class_ids, seed=args.seed
    )
    transform = build_transform(args.input_size)

    print(f"Loading frozen backbone {args.model}")
    backbone = AutoModel.from_pretrained(
        args.model, trust_remote_code=True
    ).to(device).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    head = MultiScaleDAMPHead(
        stage_channels=args.stage_channels,
        global_dim=args.stage_channels[-1],
        embed_dim=args.embed_dim,
        adapter_dim=args.adapter_dim,
        dropout=args.dropout,
        use_residual_adapters=not args.no_residual_adapters,
    ).to(device)
    classifier = DAMPPrototypeClassifier(
        foreground_fraction=args.foreground_fraction,
        query_fraction=args.query_fraction,
        token_temperature=args.token_temperature,
        background_weight=args.background_weight,
        competitive_selection=not args.no_competitive_selection,
        score_mode=args.score_mode,
    ).to(device)
    print(f"Trainable DAMP head parameters: {head.trainable_parameter_count():,}")
    optimizer = torch.optim.AdamW(
        list(head.parameters()) + list(classifier.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.train_episodes), eta_min=args.learning_rate * 0.05
    )

    start_episode = 0
    best_development = -float("inf")
    best_path = output / "best_damp_mamba.pt"
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        head.load_state_dict(checkpoint["head"])
        classifier.load_state_dict(checkpoint["classifier"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_episode = int(checkpoint.get("episode", 0))
        best_development = float(checkpoint.get("best_development", best_development))

    history = []
    degradation_rng = random.Random(args.seed + 17)
    rolling = []
    for episode_number in range(start_episode + 1, args.train_episodes + 1):
        shot = int(random.choice(args.train_shots))
        episode = train_sampler.sample(
            args.train_ways, shot=shot, queries=args.train_queries
        )
        metrics = train_one_episode(
            backbone,
            head,
            classifier,
            dataset["train"],
            episode,
            transform,
            optimizer,
            device,
            degradation_rng,
            args.consistency_weight,
            args.separation_weight,
            args.separation_margin,
        )
        scheduler.step()
        rolling.append(metrics)
        if episode_number % 20 == 0:
            mean_loss = np.mean([item["loss"] for item in rolling[-20:]])
            mean_accuracy = np.mean([item["train_accuracy"] for item in rolling[-20:]])
            print(
                f"episode={episode_number:4d} shot={shot} "
                f"loss={mean_loss:.4f} train_acc={100*mean_accuracy:.2f}%"
            )
        if episode_number % args.development_every == 0 or episode_number == args.train_episodes:
            # Recreate the sampler so every checkpoint sees exactly the same
            # development episodes instead of a moving validation target.
            development_sampler = EpisodeSampler(
                train_labels,
                development_indices,
                train_class_ids,
                seed=args.seed + 1,
            )
            development_accuracy = evaluate_online(
                backbone,
                head,
                classifier,
                dataset["train"],
                development_sampler,
                transform,
                device,
                episodes=args.development_episodes,
                ways=args.train_ways,
                shot=1,
                queries=args.train_queries,
            )
            row = {
                "episode": episode_number,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "development_1shot_accuracy": development_accuracy,
                **{key: float(np.mean([item[key] for item in rolling[-args.development_every:]])) for key in metrics},
            }
            history.append(row)
            write_csv(output / "training_history.csv", history)
            print(
                f"development episode={episode_number} "
                f"1-shot accuracy={100*development_accuracy:.2f}%"
            )
            if development_accuracy > best_development:
                best_development = development_accuracy
                torch.save({
                    "episode": episode_number,
                    "best_development": best_development,
                    "head": head.state_dict(),
                    "classifier": classifier.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "args": vars(args),
                    "class_names": class_names,
                    "protocol": protocol,
                }, best_path)

    checkpoint = torch.load(best_path, map_location=device)
    head.load_state_dict(checkpoint["head"])
    classifier.load_state_dict(checkpoint["classifier"])
    print(
        f"Loaded best checkpoint from episode {checkpoint['episode']} "
        f"with development accuracy {100*checkpoint['best_development']:.2f}%"
    )

    test_labels = np.asarray(dataset["test"]["label"])
    selected_test_indices = np.flatnonzero(np.isin(test_labels, eval_class_ids))
    fingerprint = state_fingerprint(head, classifier)
    bank = extract_feature_bank(
        backbone,
        head,
        dataset["test"],
        selected_test_indices,
        transform,
        device,
        args.batch_size,
        args.workers,
        output / "test_damp_feature_bank.npz",
        fingerprint,
    )
    rows, paired_rows, matrices = evaluate_feature_bank(
        bank,
        classifier,
        eval_class_ids,
        args.eval_shots,
        args.eval_episodes,
        args.eval_queries,
        actual_eval_ways,
        args.seed + 2,
        device,
    )
    write_csv(output / "test_results.csv", rows)
    write_csv(output / "test_paired_deltas.csv", paired_rows)
    save_plots(
        output,
        rows,
        paired_rows,
        matrices,
        class_names,
        eval_class_ids,
        actual_eval_ways,
    )
    run_config = vars(args).copy()
    run_config.update({
        "protocol": protocol,
        "train_class_ids": train_class_ids,
        "train_class_names": [class_names[index] for index in train_class_ids],
        "eval_class_ids": eval_class_ids,
        "eval_class_names": [class_names[index] for index in eval_class_ids],
        "best_episode": checkpoint["episode"],
        "best_development_accuracy": checkpoint["best_development"],
        "feature_fingerprint": fingerprint,
        "trainable_head_parameters": head.trainable_parameter_count(),
    })
    (output / "protocol.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for row in rows:
        print(
            f"{row['method']:18s} {row['ways']}-way {row['shot']}-shot "
            f"acc={100*row['accuracy']:.2f}±{100*row['accuracy_ci95']:.2f} "
            f"macro-F1={100*row['macro_f1']:.2f}"
        )
    for row in paired_rows:
        print(
            f"{row['comparison']:32s} {row['shot']}-shot "
            f"delta={100*row['mean_accuracy_delta']:+.2f}±{100*row['delta_ci95']:.2f}"
        )


if __name__ == "__main__":
    main()
