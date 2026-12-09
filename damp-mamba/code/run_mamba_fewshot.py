import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from datasets import concatenate_datasets, load_dataset
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from tqdm import tqdm
from transformers import AutoModel


LABELS = [
    "coral", "crab", "diver", "eel", "fish", "fishInGroups", "flatworm",
    "jellyfish", "marine_dolphin", "octopus", "rayfish", "seaAnemone",
    "seaCucumber", "seaSlug", "seaUrchin", "shark", "shrimp", "squid",
    "starfish", "turtle",
]
TEST_CLASSES = [1, 6, 12, 14, 18]


def degrade(image, view):
    image = image.convert("RGB")
    if view == 0:
        return image
    if view == 1:  # cyan/blue cast with red attenuation
        a = np.asarray(image, dtype=np.float32)
        a[..., 0] *= 0.55
        a[..., 1] *= 0.90
        a[..., 2] = np.minimum(255, a[..., 2] * 1.08)
        return Image.fromarray(a.astype(np.uint8))
    if view == 2:
        return ImageEnhance.Contrast(image).enhance(0.60)
    return image.filter(ImageFilter.GaussianBlur(radius=1.5))


class MultiViewDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.tf = Compose([
            Resize((224, 224)), ToTensor(),
            Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset[index]
        views = torch.stack([self.tf(degrade(row["image"], v)) for v in range(4)])
        return views, int(row["label"])


def extract_features(dataset, cache_path, batch_size, workers):
    if cache_path.exists():
        cache = np.load(cache_path)
        return cache["features"], cache["labels"]
    model = AutoModel.from_pretrained(
        "nvidia/MambaVision-T-1K", trust_remote_code=True
    ).cuda().eval()
    loader = DataLoader(
        MultiViewDataset(dataset), batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=True,
    )
    features, labels = [], []
    with torch.inference_mode():
        for views, target in tqdm(loader, desc="Caching MambaVision features"):
            b, v, c, h, w = views.shape
            pooled = model(views.reshape(b * v, c, h, w).cuda(non_blocking=True))[0]
            pooled = F.normalize(pooled.float(), dim=-1).reshape(b, v, -1)
            features.append(pooled.cpu().numpy().astype(np.float16))
            labels.append(target.numpy())
    features = np.concatenate(features)
    labels = np.concatenate(labels)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, features=features, labels=labels)
    return features, labels


def prototype(support, method, tau):
    # support: [shot, 4, dim], view 0 is the undegraded image.
    x = torch.from_numpy(support.astype(np.float32))
    if method == "ProtoNet":
        return F.normalize(x[:, 0].mean(0), dim=0)
    if method == "Uniform-MV":
        return F.normalize(x.mean((0, 1)), dim=0)
    agreement = F.cosine_similarity(x[:, :1], x, dim=-1)
    weights = torch.exp(-(1.0 - agreement) / tau)
    per_image = (x * weights[..., None]).sum(1) / weights.sum(1, keepdim=True)
    return F.normalize(per_image.mean(0), dim=0)


def aggregate_queries(query, method, tau):
    x = torch.from_numpy(query.astype(np.float32))
    if method == "ProtoNet":
        return F.normalize(x[:, 0], dim=-1)
    if method == "Uniform-MV":
        return F.normalize(x.mean(1), dim=-1)
    agreement = F.cosine_similarity(x[:, :1], x, dim=-1)
    weights = torch.exp(-(1.0 - agreement) / tau)
    aggregated = (x * weights[..., None]).sum(1) / weights.sum(1, keepdim=True)
    return F.normalize(aggregated, dim=-1)


def evaluate(features, labels, shots, episodes, queries, tau, seed):
    pools = {c: np.flatnonzero(labels == c) for c in TEST_CLASSES}
    rng = np.random.default_rng(seed)
    rows, cms, paired_rows = [], {}, []
    for shot in shots:
        sampled_episodes = []
        for _ in range(episodes):
            sampled_episodes.append([
                rng.choice(pools[class_id], shot + queries, replace=False)
                for class_id in TEST_CLASSES
            ])
        per_method_accuracy = {}
        for method in ("ProtoNet", "Uniform-MV", "DUC-ProtoNet"):
            episode_metrics, total_cm = [], np.zeros((5, 5), dtype=np.int64)
            for sampled in tqdm(sampled_episodes, desc=f"{method} {shot}-shot"):
                protos, qx, qy = [], [], []
                for local_label, chosen in enumerate(sampled):
                    protos.append(prototype(features[chosen[:shot]], method, tau))
                    qx.append(features[chosen[shot:]])
                    qy.extend([local_label] * queries)
                p = torch.stack(protos)
                q = aggregate_queries(np.concatenate(qx), method, tau)
                pred = (q @ p.T).argmax(1).numpy()
                qy = np.asarray(qy)
                episode_metrics.append([
                    accuracy_score(qy, pred),
                    f1_score(qy, pred, average="macro"),
                    balanced_accuracy_score(qy, pred),
                ])
                total_cm += confusion_matrix(qy, pred, labels=np.arange(5))
            values = np.asarray(episode_metrics)
            per_method_accuracy[method] = values[:, 0]
            means = values.mean(0)
            ci95 = 1.96 * values.std(0, ddof=1) / np.sqrt(episodes)
            rows.append({
                "method": method, "shot": shot, "episodes": episodes,
                "accuracy": means[0], "accuracy_ci95": ci95[0],
                "macro_f1": means[1], "macro_f1_ci95": ci95[1],
                "balanced_accuracy": means[2], "balanced_accuracy_ci95": ci95[2],
            })
            cms[f"{method}_{shot}"] = total_cm
        for compared in ("Uniform-MV", "DUC-ProtoNet"):
            delta = per_method_accuracy[compared] - per_method_accuracy["ProtoNet"]
            paired_rows.append({
                "shot": shot, "comparison": f"{compared} - ProtoNet",
                "mean_accuracy_delta": delta.mean(),
                "delta_ci95": 1.96 * delta.std(ddof=1) / np.sqrt(episodes),
            })
    return rows, cms, paired_rows


def save_outputs(rows, cms, paired_rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "fewshot_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    with (output_dir / "paired_deltas.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=paired_rows[0].keys())
        writer.writeheader(); writer.writerows(paired_rows)
    (output_dir / "class_split.json").write_text(json.dumps({
        "test_ids": TEST_CLASSES, "test_names": [LABELS[i] for i in TEST_CLASSES]
    }, indent=2), encoding="utf-8")
    methods = ["ProtoNet", "Uniform-MV", "DUC-ProtoNet"]
    shots = sorted({r["shot"] for r in rows})
    x = np.arange(len(shots)); width = 0.25
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for j, method in enumerate(methods):
        selected = [next(r for r in rows if r["method"] == method and r["shot"] == s) for s in shots]
        ax.bar(x + (j - 1) * width, [100*r["accuracy"] for r in selected], width,
               yerr=[100*r["accuracy_ci95"] for r in selected], capsize=3, label=method)
    ax.set_xticks(x, [f"{s}-shot" for s in shots]); ax.set_ylabel("Accuracy (%)")
    ax.set_title("5-way few-shot recognition on AQUA20"); ax.legend(); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(output_dir / "accuracy_comparison.png", dpi=300); plt.close(fig)
    key = f"DUC-ProtoNet_{max(shots)}"; cm = cms[key]
    fig, ax = plt.subplots(figsize=(5.2, 4.4)); im = ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    names = [LABELS[i] for i in TEST_CLASSES]
    ax.set_xticks(range(5), names, rotation=35, ha="right"); ax.set_yticks(range(5), names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"DUC-ProtoNet {max(shots)}-shot")
    fig.colorbar(im, ax=ax, fraction=.046); fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=300); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/AQUA20")
    parser.add_argument("--output", default="results/mambavision_t")
    parser.add_argument("--cache", default="cache/mambavision_t_4views.npz")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--queries", type=int, default=10)
    parser.add_argument("--tau", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    data = Path(args.data)
    ds = load_dataset("parquet", data_files={
        "train": str(data / "train-00000-of-00001.parquet"),
        "test": str(data / "test-00000-of-00001.parquet"),
    })
    merged = concatenate_datasets([ds["train"], ds["test"]])
    features, labels = extract_features(merged, Path(args.cache), args.batch_size, args.workers)
    rows, cms, paired_rows = evaluate(features, labels, [1, 3, 5], args.episodes, args.queries, args.tau, args.seed)
    save_outputs(rows, cms, paired_rows, Path(args.output))
    for r in rows:
        print(f'{r["method"]:12s} {r["shot"]}-shot acc={100*r["accuracy"]:.2f}±{100*r["accuracy_ci95"]:.2f}')
    for r in paired_rows:
        print(f'{r["comparison"]:28s} {r["shot"]}-shot delta={100*r["mean_accuracy_delta"]:+.2f}±{100*r["delta_ci95"]:.2f}')


if __name__ == "__main__":
    main()
