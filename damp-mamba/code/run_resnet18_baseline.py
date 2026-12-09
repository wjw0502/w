"""Frozen ImageNet-pretrained ResNet-18 comparison under the same episodes."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import concatenate_datasets, load_dataset
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm

from run_mamba_fewshot import MultiViewDataset, evaluate, save_outputs


def extract(dataset, cache, batch_size, workers):
    if cache.exists():
        d = np.load(cache)
        return d["features"], d["labels"]
    backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
    model = torch.nn.Sequential(*list(backbone.children())[:-1]).cuda().eval()
    loader = DataLoader(MultiViewDataset(dataset), batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=True)
    features, labels = [], []
    with torch.inference_mode():
        for views, target in tqdm(loader, desc="Caching ResNet-18 features"):
            b, v, c, h, w = views.shape
            z = model(views.reshape(b*v, c, h, w).cuda(non_blocking=True)).flatten(1)
            z = F.normalize(z.float(), dim=-1).reshape(b, v, -1)
            features.append(z.cpu().numpy().astype(np.float16)); labels.append(target.numpy())
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, features=np.concatenate(features), labels=np.concatenate(labels))
    d = np.load(cache)
    return d["features"], d["labels"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/AQUA20")
    p.add_argument("--cache", default="cache/resnet18_4views.npz")
    p.add_argument("--output", default="results/resnet18")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--queries", type=int, default=10)
    p.add_argument("--tau", type=float, default=.20)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    root = Path(a.data)
    d = load_dataset("parquet", data_files={"train": str(root / "train-00000-of-00001.parquet"),
                                              "test": str(root / "test-00000-of-00001.parquet")})
    features, labels = extract(concatenate_datasets([d["train"], d["test"]]), Path(a.cache), a.batch_size, a.workers)
    rows, cms, paired = evaluate(features, labels, [1, 3, 5], a.episodes, a.queries, a.tau, a.seed)
    save_outputs(rows, cms, paired, Path(a.output))
    for r in rows:
        print(f'ResNet18 {r["method"]:12s} {r["shot"]}-shot acc={100*r["accuracy"]:.2f}±{100*r["accuracy_ci95"]:.2f}')


if __name__ == "__main__":
    main()
