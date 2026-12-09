"""Full-way, training-free few-shot evaluation for AQUA20 or ImageFolder data."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import concatenate_datasets, load_dataset
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from tqdm import tqdm

from run_mamba_fewshot import aggregate_queries, extract_features, prototype


METHODS = ("ProtoNet", "Uniform-MV", "DUC-ProtoNet")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FolderRows:
    """Read a directory whose direct children are species folders."""

    def __init__(self, root):
        root = Path(root)
        class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
        if len(class_dirs) < 2:
            raise ValueError(
                f"{root} must directly contain species folders; found {len(class_dirs)}"
            )
        self.class_names = [p.name for p in class_dirs]
        self.samples = []
        for label, class_dir in enumerate(class_dirs):
            files = sorted(
                p for p in class_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in EXTENSIONS
            )
            self.samples.extend((path, label) for path in files)
        if not self.samples:
            raise ValueError(f"No images found below {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return {"image": image.convert("RGB"), "label": label}


def load_rows(kind, data_path):
    data_path = Path(data_path)
    if kind == "aqua20":
        dataset = load_dataset("parquet", data_files={
            "train": str(data_path / "train-00000-of-00001.parquet"),
            "test": str(data_path / "test-00000-of-00001.parquet"),
        })
        rows = concatenate_datasets([dataset["train"], dataset["test"]])
        names = list(dataset["train"].features["label"].names)
        return rows, names
    rows = FolderRows(data_path)
    return rows, rows.class_names


def make_fixed_tasks(pools, classes, shot, queries, episodes, rng):
    return [[
        rng.choice(pools[class_id], shot + queries, replace=False)
        for class_id in classes
    ] for _ in range(episodes)]


def make_variable_tasks(pools, classes, queries, episodes, rng):
    base = np.resize(np.arange(1, 6), len(classes))
    tasks = []
    for _ in range(episodes):
        shots = rng.permutation(base)
        tasks.append([
            (int(shot), rng.choice(pools[class_id], int(shot) + queries, replace=False))
            for class_id, shot in zip(classes, shots)
        ])
    return tasks


def score(features, tasks, method, queries, tau, variable=False):
    n_way = len(tasks[0])
    episode_metrics = []
    total_cm = np.zeros((n_way, n_way), dtype=np.int64)
    for task in tqdm(tasks, desc=f"{method} {'variable' if variable else 'fixed'}"):
        protos, query_x, query_y = [], [], []
        for local_label, item in enumerate(task):
            if variable:
                shot, chosen = item
            else:
                chosen = item
                shot = len(chosen) - queries
            protos.append(prototype(features[chosen[:shot]], method, tau))
            query_x.append(features[chosen[shot:]])
            query_y.extend([local_label] * queries)
        p = torch.stack(protos)
        q = aggregate_queries(np.concatenate(query_x), method, tau)
        prediction = (q @ p.T).argmax(1).numpy()
        target = np.asarray(query_y)
        episode_metrics.append([
            accuracy_score(target, prediction),
            f1_score(target, prediction, average="macro", zero_division=0),
        ])
        total_cm += confusion_matrix(target, prediction, labels=np.arange(n_way))
    return np.asarray(episode_metrics), total_cm


def result_row(setting, method, values, episodes, n_way):
    mean = values.mean(0)
    ci = 1.96 * values.std(0, ddof=1) / np.sqrt(episodes)
    return {
        "setting": setting, "n_way": n_way, "method": method,
        "episodes": episodes, "accuracy": mean[0], "accuracy_ci95": ci[0],
        "macro_f1": mean[1], "macro_f1_ci95": ci[1],
    }


def evaluate(features, labels, class_names, episodes, queries, tau, seed):
    classes = sorted(int(c) for c in np.unique(labels))
    if classes != list(range(len(class_names))):
        raise ValueError("Dataset labels are not contiguous or do not match class names")
    pools = {c: np.flatnonzero(labels == c) for c in classes}
    minimum = queries + 5
    too_small = {class_names[c]: len(pools[c]) for c in classes if len(pools[c]) < minimum}
    if too_small:
        raise ValueError(f"Classes with fewer than {minimum} images: {too_small}")
    rng = np.random.default_rng(seed)
    rows, paired, cms = [], [], {}
    for shot in (1, 3, 5):
        tasks = make_fixed_tasks(pools, classes, shot, queries, episodes, rng)
        accuracies = {}
        for method in METHODS:
            values, cm = score(features, tasks, method, queries, tau)
            accuracies[method] = values[:, 0]
            rows.append(result_row(f"{shot}-shot", method, values, episodes, len(classes)))
            cms[f"{method}_{shot}"] = cm
        for method in METHODS[1:]:
            delta = accuracies[method] - accuracies["ProtoNet"]
            paired.append({
                "setting": f"{shot}-shot", "comparison": f"{method} - ProtoNet",
                "mean_accuracy_delta": delta.mean(),
                "delta_ci95": 1.96 * delta.std(ddof=1) / np.sqrt(episodes),
            })
    tasks = make_variable_tasks(pools, classes, queries, episodes, rng)
    accuracies = {}
    for method in METHODS:
        values, cm = score(features, tasks, method, queries, tau, variable=True)
        accuracies[method] = values[:, 0]
        rows.append(result_row("variable-shot-1-to-5", method, values, episodes, len(classes)))
        cms[f"{method}_variable"] = cm
    for method in METHODS[1:]:
        delta = accuracies[method] - accuracies["ProtoNet"]
        paired.append({
            "setting": "variable-shot-1-to-5", "comparison": f"{method} - ProtoNet",
            "mean_accuracy_delta": delta.mean(),
            "delta_ci95": 1.96 * delta.std(ddof=1) / np.sqrt(episodes),
        })
    return rows, paired, cms


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_outputs(output, rows, paired, cms, class_names, dataset_name, args):
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "fullway_results.csv", rows)
    write_csv(output / "paired_deltas.csv", paired)
    config = vars(args).copy()
    config.update({"dataset_name": dataset_name, "class_names": class_names})
    (output / "protocol.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    settings = ["1-shot", "3-shot", "5-shot", "variable-shot-1-to-5"]
    x = np.arange(len(settings)); width = .25
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for index, method in enumerate(METHODS):
        selected = [next(r for r in rows if r["setting"] == s and r["method"] == method) for s in settings]
        ax.bar(
            x + (index - 1) * width,
            [100 * r["accuracy"] for r in selected], width,
            yerr=[100 * r["accuracy_ci95"] for r in selected], capsize=3,
            label=method,
        )
    ax.set_xticks(x, ["1-shot", "3-shot", "5-shot", "variable"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"{len(class_names)}-way recognition on {dataset_name}")
    ax.grid(axis="y", alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(output / "accuracy_comparison.png", dpi=300); plt.close(fig)

    deltas = [r for r in paired if r["comparison"].startswith("DUC")]
    values = [100 * r["mean_accuracy_delta"] for r in deltas]
    errors = [100 * r["delta_ci95"] for r in deltas]
    fig, ax = plt.subplots(figsize=(6.3, 3.7))
    ax.bar(range(4), values, yerr=errors, capsize=4,
           color=["#2b8cbe" if value >= 0 else "#d95f0e" for value in values])
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xticks(range(4), ["1-shot", "3-shot", "5-shot", "variable"])
    ax.set_ylabel("Paired accuracy delta (percentage points)")
    ax.set_title("DUC-ProtoNet minus ProtoNet")
    ax.grid(axis="y", alpha=.25); fig.tight_layout()
    fig.savefig(output / "paired_delta.png", dpi=300); plt.close(fig)

    cm = cms["DUC-ProtoNet_5"]
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    np.savetxt(output / "duc_5shot_confusion_matrix.csv", norm, delimiter=",")
    side = max(8.0, len(class_names) * .42)
    fig, ax = plt.subplots(figsize=(side, side * .86))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=55, ha="right", fontsize=7)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"DUC-ProtoNet 5-shot on {dataset_name}")
    fig.colorbar(im, ax=ax, fraction=.046); fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=300); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("aqua20", "imagefolder"), required=True)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--data", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--queries", type=int, default=5)
    parser.add_argument("--tau", type=float, default=.20)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    rows_data, class_names = load_rows(args.dataset, args.data)
    print(f"images={len(rows_data)} classes={len(class_names)}")
    print("class_names=", class_names)
    features, labels = extract_features(
        rows_data, Path(args.cache), args.batch_size, args.workers
    )
    rows, paired, cms = evaluate(
        features, labels, class_names, args.episodes, args.queries, args.tau, args.seed
    )
    dataset_name = args.dataset_name or args.dataset
    save_outputs(Path(args.output), rows, paired, cms, class_names, dataset_name, args)
    for row in rows:
        print(
            f'{dataset_name:18s} {row["method"]:12s} {row["setting"]:22s} '
            f'acc={100*row["accuracy"]:.2f}±{100*row["accuracy_ci95"]:.2f}'
        )
    for row in paired:
        print(
            f'{row["comparison"]:28s} {row["setting"]:22s} '
            f'delta={100*row["mean_accuracy_delta"]:+.2f}±{100*row["delta_ci95"]:.2f}'
        )


if __name__ == "__main__":
    main()
