"""Fast query-only degradation robustness comparison for saved checkpoints.

Every test image is encoded once per condition, then episodes are sampled from
the cached feature banks. Supports remain clean; only queries are degraded.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel

from damp_mamba_model import DAMPPrototypeClassifier, MultiScaleDAMPHead
from run_damp_mamba import BankEpisodeSampler, FeatureBank, build_transform, frozen_backbone_forward, state_fingerprint


def degrade(image: Image.Image, condition: str, rng: random.Random) -> Image.Image:
    image = image.convert("RGB")
    array = np.asarray(image, dtype=np.float32).copy()
    if condition == "mild":
        red, green, blue = (0.70, 0.88), (0.82, 0.98), (1.00, 1.10)
        contrast, color, blur = (0.72, 0.90), (0.76, 0.96), (0.20, 0.90)
    elif condition == "severe":
        red, green, blue = (0.42, 0.68), (0.64, 0.86), (1.02, 1.18)
        contrast, color, blur = (0.42, 0.68), (0.55, 0.82), (0.80, 1.80)
    else:
        return image
    array[..., 0] *= rng.uniform(*red)
    array[..., 1] *= rng.uniform(*green)
    array[..., 2] *= rng.uniform(*blue)
    image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(*contrast))
    image = ImageEnhance.Color(image).enhance(rng.uniform(*color))
    return image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(*blur)))


class Images(Dataset):
    def __init__(self, dataset, transform, condition, seed):
        self.dataset, self.transform, self.condition, self.seed = dataset, transform, condition, seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset[int(index)]
        image = row["image"].convert("RGB")
        if self.condition != "clean":
            image = degrade(image, self.condition, random.Random(self.seed + int(index)))
        return self.transform(image), int(row["label"]), int(index)


def load_model(path: Path, device):
    checkpoint = torch.load(path, map_location=device)
    args = checkpoint["args"]
    head = MultiScaleDAMPHead(args["stage_channels"], args["stage_channels"][-1], args["embed_dim"], args["adapter_dim"], args["dropout"], not args["no_residual_adapters"]).to(device).eval()
    classifier = DAMPPrototypeClassifier(
        foreground_fraction=args["foreground_fraction"],
        query_fraction=args["query_fraction"],
        token_temperature=args["token_temperature"],
        background_weight=args["background_weight"],
        competitive_selection=not args["no_competitive_selection"],
        score_mode=args["score_mode"],
    ).to(device).eval()
    head.load_state_dict(checkpoint["head"])
    classifier.load_state_dict(checkpoint["classifier"])
    return head, classifier


@torch.inference_mode()
def make_bank(backbone, head, dataset, transform, device, condition, seed, batch_size, workers, cache_path, fingerprint):
    if cache_path.exists():
        cached = np.load(cache_path)
        if str(cached["fingerprint"].item()) == fingerprint:
            print(f"Using cached {condition} features", flush=True)
            return FeatureBank(torch.from_numpy(cached["raw_global"]), torch.from_numpy(cached["adapted_global"]), torch.from_numpy(cached["tokens"]), cached["labels"], cached["dataset_indices"])
    loader = DataLoader(Images(dataset, transform, condition, seed), batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda")
    raw, global_values, tokens, labels, indices = [], [], [], [], []
    for images, targets, batch_indices in tqdm(loader, desc=f"Caching {condition} features"):
        pooled, features = frozen_backbone_forward(backbone, images.to(device, non_blocking=True))
        adapted, local_tokens = head(pooled, features)
        raw.append(torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().half())
        global_values.append(adapted.cpu().half())
        tokens.append(local_tokens.cpu().half())
        labels.append(targets.numpy())
        indices.append(batch_indices.numpy())
    bank = FeatureBank(torch.cat(raw), torch.cat(global_values), torch.cat(tokens), np.concatenate(labels), np.concatenate(indices))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, fingerprint=np.asarray(fingerprint), raw_global=bank.raw_global.numpy(), adapted_global=bank.adapted_global.numpy(), tokens=bank.tokens.numpy(), labels=bank.labels, dataset_indices=bank.dataset_indices)
    return bank


def take(tensor, indices, device):
    return tensor.index_select(0, torch.as_tensor(indices.reshape(-1), dtype=torch.long)).float().to(device, non_blocking=True)


@torch.inference_mode()
def score(clean_bank, query_bank, classifier, class_ids, episodes, ways, shot, queries, seed, device, label):
    sampler = BankEpisodeSampler(clean_bank.labels, class_ids, seed)
    values = []
    for _ in tqdm(range(episodes), desc=f"Evaluating {label}"):
        episode = sampler.sample(ways, shot, queries)
        support_global = take(clean_bank.adapted_global, episode.support_indices, device).reshape(ways, shot, -1)
        support_tokens = take(clean_bank.tokens, episode.support_indices, device).reshape(ways, shot, clean_bank.tokens.shape[1], clean_bank.tokens.shape[2])
        query_global = take(query_bank.adapted_global, episode.query_indices, device)
        query_tokens = take(query_bank.tokens, episode.query_indices, device)
        prototypes = classifier.build_prototypes(support_global, support_tokens)
        predictions = classifier.score_queries(query_global, query_tokens, prototypes)[0].argmax(1)
        targets = torch.arange(ways, device=device).repeat_interleave(queries)
        values.append(float((predictions == targets).float().mean().cpu()))
    values = np.asarray(values)
    return float(values.mean()), float(1.96 * values.std(ddof=1) / math.sqrt(len(values)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--without-consistency", required=True)
    parser.add_argument("--with-consistency", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--shot", type=int, default=1)
    parser.add_argument("--queries", type=int, default=5)
    parser.add_argument("--ways", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_dataset("parquet", data_files={"test": str(Path(args.data) / "test-00000-of-00001.parquet")})["test"]
    class_ids = sorted(np.unique(np.asarray(dataset["label"])).astype(int).tolist())
    ways = len(class_ids) if args.ways <= 0 else args.ways
    transform, output = build_transform(224), Path(args.output)
    print("Loading frozen backbone nvidia/MambaVision-T-1K", flush=True)
    backbone = AutoModel.from_pretrained("nvidia/MambaVision-T-1K", trust_remote_code=True).to(device).eval()
    for parameter in backbone.parameters(): parameter.requires_grad_(False)
    rows = []
    for variant, checkpoint in (("w/o degradation consistency", Path(args.without_consistency)), ("Full DAMP-Mamba", Path(args.with_consistency))):
        head, classifier = load_model(checkpoint, device)
        fingerprint = state_fingerprint(head, classifier)
        print(f"\n=== {variant} ===", flush=True)
        clean_bank = make_bank(backbone, head, dataset, transform, device, "clean", args.seed, args.batch_size, args.workers, output / "cache" / f"{fingerprint}_clean.npz", fingerprint)
        for condition in ("clean", "mild", "severe"):
            query_bank = clean_bank if condition == "clean" else make_bank(backbone, head, dataset, transform, device, condition, args.seed, args.batch_size, args.workers, output / "cache" / f"{fingerprint}_{condition}.npz", fingerprint)
            accuracy, ci95 = score(clean_bank, query_bank, classifier, class_ids, args.episodes, ways, args.shot, args.queries, args.seed + 2, device, f"{variant}: {condition}")
            rows.append({"variant": variant, "condition": condition, "ways": ways, "shot": args.shot, "episodes": args.episodes, "accuracy": accuracy, "accuracy_ci95": ci95})
            print(f"{condition:6s} {ways}-way {args.shot}-shot acc={100*accuracy:.2f}±{100*ci95:.2f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "query_degradation_robustness.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f"Saved {output / 'query_degradation_robustness.csv'}", flush=True)


if __name__ == "__main__":
    main()
