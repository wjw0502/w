"""AQUA20 full-way evaluation with development-selected adaptive residual DUC.

The official train split is used only to select the residual coefficient.  The
official test split is then evaluated once with matched episodic tasks.
"""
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from tqdm import tqdm

from run_mamba_fewshot import aggregate_queries, extract_features, prototype


METHODS = ("ProtoNet", "Uniform-MV", "DUC-ProtoNet", "AR-DUC")
SETTINGS = ("1-shot", "3-shot", "5-shot", "variable-shot-1-to-5")


def ar_descriptors(samples, tau, alpha):
    """Conservatively move original descriptors toward reliable degraded views."""
    x = torch.from_numpy(samples.astype(np.float32))
    original = x[:, 0]
    degraded = x[:, 1:]
    agreement = F.cosine_similarity(original[:, None], degraded, dim=-1)
    weights = torch.exp(-(1.0 - agreement) / tau)
    degraded_center = (
        (degraded * weights[..., None]).sum(1)
        / weights.sum(1, keepdim=True).clamp_min(1e-8)
    )
    reliability = weights.mean(1).clamp(0.0, 1.0)
    residual = degraded_center - original
    fused = original + alpha * reliability[:, None] * residual
    return F.normalize(fused, dim=-1)


def reliability_values(samples, tau):
    x = torch.from_numpy(samples.astype(np.float32))
    original = x[:, 0]
    degraded = x[:, 1:]
    agreement = F.cosine_similarity(original[:, None], degraded, dim=-1)
    return torch.exp(-(1.0 - agreement) / tau).mean(1).numpy()


def support_prototype(samples, method, tau, alpha):
    if method == "AR-DUC":
        return F.normalize(ar_descriptors(samples, tau, alpha).mean(0), dim=0)
    return prototype(samples, method, tau)


def query_descriptors(samples, method, tau, alpha):
    if method == "AR-DUC":
        return ar_descriptors(samples, tau, alpha)
    return aggregate_queries(samples, method, tau)


def class_pools(labels):
    classes = sorted(int(value) for value in np.unique(labels))
    if classes != list(range(len(classes))):
        raise ValueError(f"Expected contiguous labels beginning at zero, got {classes}")
    return classes, {class_id: np.flatnonzero(labels == class_id) for class_id in classes}


def check_pool_sizes(pools, names, queries):
    minimum = queries + 5
    too_small = {names[c]: len(indices) for c, indices in pools.items() if len(indices) < minimum}
    if too_small:
        raise ValueError(
            f"Every class needs at least {minimum} images for 5-shot evaluation; "
            f"insufficient classes: {too_small}"
        )


def make_tasks(pools, classes, shot, queries, episodes, rng):
    return [[
        rng.choice(pools[class_id], shot + queries, replace=False)
        for class_id in classes
    ] for _ in range(episodes)]


def make_variable_tasks(pools, classes, queries, episodes, rng):
    allocation = np.resize(np.arange(1, 6), len(classes))
    tasks = []
    for _ in range(episodes):
        shots = rng.permutation(allocation)
        tasks.append([
            (int(shot), rng.choice(pools[class_id], int(shot) + queries, replace=False))
            for class_id, shot in zip(classes, shots)
        ])
    return tasks


def score(features, tasks, method, queries, tau, alpha, variable, progress=True):
    n_way = len(tasks[0])
    metrics = []
    matrix = np.zeros((n_way, n_way), dtype=np.int64)
    iterator = tqdm(
        tasks,
        desc=f"{method} {'variable' if variable else 'fixed'}",
        disable=not progress,
    )
    for task in iterator:
        prototypes, query_x, query_y = [], [], []
        for local_label, item in enumerate(task):
            if variable:
                shot, chosen = item
            else:
                chosen = item
                shot = len(chosen) - queries
            prototypes.append(
                support_prototype(features[chosen[:shot]], method, tau, alpha)
            )
            query_x.append(features[chosen[shot:]])
            query_y.extend([local_label] * queries)
        p = torch.stack(prototypes)
        q = query_descriptors(np.concatenate(query_x), method, tau, alpha)
        prediction = (q @ p.T).argmax(1).numpy()
        target = np.asarray(query_y)
        metrics.append([
            accuracy_score(target, prediction),
            f1_score(target, prediction, average="macro", zero_division=0),
        ])
        matrix += confusion_matrix(target, prediction, labels=np.arange(n_way))
    return np.asarray(metrics), matrix


def build_task_sets(labels, episodes, queries, seed):
    classes, pools = class_pools(labels)
    rng = np.random.default_rng(seed)
    tasks = {
        f"{shot}-shot": make_tasks(pools, classes, shot, queries, episodes, rng)
        for shot in (1, 3, 5)
    }
    tasks["variable-shot-1-to-5"] = make_variable_tasks(
        pools, classes, queries, episodes, rng
    )
    return classes, pools, tasks


def select_alpha(features, labels, candidates, episodes, queries, tau, seed):
    _, pools, tasks = build_task_sets(labels, episodes, queries, seed)
    rows = []
    for alpha in candidates:
        setting_accuracy = []
        for setting in SETTINGS:
            values, _ = score(
                features, tasks[setting], "AR-DUC", queries, tau, alpha,
                setting.startswith("variable"), progress=False,
            )
            setting_accuracy.append(float(values[:, 0].mean()))
            rows.append({
                "alpha": alpha,
                "setting": setting,
                "development_accuracy": float(values[:, 0].mean()),
            })
        rows.append({
            "alpha": alpha,
            "setting": "mean-over-four-settings",
            "development_accuracy": float(np.mean(setting_accuracy)),
        })
        print(
            f"development alpha={alpha:.3f} "
            f"mean_accuracy={100*np.mean(setting_accuracy):.2f}%"
        )
    summary = [row for row in rows if row["setting"] == "mean-over-four-settings"]
    # In an exact tie, prefer the smaller and therefore more conservative update.
    best = max(summary, key=lambda row: (row["development_accuracy"], -row["alpha"]))
    return float(best["alpha"]), rows


def result_row(setting, method, values, episodes, n_way, alpha):
    mean = values.mean(0)
    ci95 = 1.96 * values.std(0, ddof=1) / np.sqrt(episodes)
    return {
        "setting": setting,
        "n_way": n_way,
        "method": method,
        "selected_alpha": alpha if method == "AR-DUC" else "",
        "episodes": episodes,
        "accuracy": mean[0],
        "accuracy_ci95": ci95[0],
        "macro_f1": mean[1],
        "macro_f1_ci95": ci95[1],
    }


def evaluate_test(features, labels, names, alpha, episodes, queries, tau, seed):
    classes, pools, tasks = build_task_sets(labels, episodes, queries, seed)
    check_pool_sizes(pools, names, queries)
    rows, paired, matrices = [], [], {}
    for setting in SETTINGS:
        variable = setting.startswith("variable")
        accuracies = {}
        for method in METHODS:
            values, matrix = score(
                features, tasks[setting], method, queries, tau, alpha, variable
            )
            accuracies[method] = values[:, 0]
            matrices[f"{method}_{setting}"] = matrix
            rows.append(result_row(setting, method, values, episodes, len(classes), alpha))
        comparisons = [
            ("Uniform-MV", "ProtoNet"),
            ("DUC-ProtoNet", "ProtoNet"),
            ("AR-DUC", "ProtoNet"),
            ("AR-DUC", "Uniform-MV"),
            ("AR-DUC", "DUC-ProtoNet"),
        ]
        for method, reference in comparisons:
            delta = accuracies[method] - accuracies[reference]
            paired.append({
                "setting": setting,
                "comparison": f"{method} - {reference}",
                "mean_accuracy_delta": delta.mean(),
                "delta_ci95": 1.96 * delta.std(ddof=1) / np.sqrt(episodes),
            })
    return rows, paired, matrices


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_outputs(
    output, rows, paired, selection, matrices, names, args, alpha,
    train_labels, test_labels, test_features,
):
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "test_results.csv", rows)
    write_csv(output / "test_paired_deltas.csv", paired)
    write_csv(output / "development_alpha_selection.csv", selection)
    split_counts = []
    for class_id, name in enumerate(names):
        split_counts.append({
            "class_id": class_id,
            "class_name": name,
            "train_images": int(np.sum(train_labels == class_id)),
            "test_images": int(np.sum(test_labels == class_id)),
        })
    write_csv(output / "dataset_split_counts.csv", split_counts)
    protocol = vars(args).copy()
    protocol.update({
        "selected_alpha": alpha,
        "class_names": names,
        "selection_split": "official AQUA20 train",
        "evaluation_split": "official AQUA20 test",
        "method_definition": (
            "z=normalize(z0+alpha*r*(zdeg-z0)); r is the mean exponential "
            "agreement of three degraded views with the original descriptor"
        ),
    })
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    x = np.arange(len(SETTINGS))
    width = 0.19
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for index, method in enumerate(METHODS):
        selected = [
            next(row for row in rows if row["setting"] == setting and row["method"] == method)
            for setting in SETTINGS
        ]
        ax.bar(
            x + (index - 1.5) * width,
            [100 * row["accuracy"] for row in selected],
            width,
            yerr=[100 * row["accuracy_ci95"] for row in selected],
            capsize=2,
            label=method,
        )
    ax.set_xticks(x, ["1-shot", "3-shot", "5-shot", "variable"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("20-way AQUA20 evaluation on the official test split")
    ax.grid(axis="y", alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "test_accuracy_comparison.png", dpi=300)
    plt.close(fig)

    ar_rows = [row for row in paired if row["comparison"] == "AR-DUC - ProtoNet"]
    values = [100 * row["mean_accuracy_delta"] for row in ar_rows]
    errors = [100 * row["delta_ci95"] for row in ar_rows]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(
        range(4), values, yerr=errors, capsize=4,
        color=["#238b45" if value >= 0 else "#cb181d" for value in values],
    )
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xticks(range(4), ["1-shot", "3-shot", "5-shot", "variable"])
    ax.set_ylabel("Paired accuracy delta (percentage points)")
    ax.set_title("AR-DUC minus ProtoNet on the official test split")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(output / "ar_duc_paired_delta.png", dpi=300)
    plt.close(fig)

    comparison_order = (
        "AR-DUC - ProtoNet", "AR-DUC - DUC-ProtoNet", "AR-DUC - Uniform-MV"
    )
    colors = ("#636363", "#3182bd", "#31a354")
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    width = .24
    for index, (comparison, color) in enumerate(zip(comparison_order, colors)):
        selected = [
            next(row for row in paired if row["setting"] == setting and row["comparison"] == comparison)
            for setting in SETTINGS
        ]
        ax.bar(
            x + (index - 1) * width,
            [100 * row["mean_accuracy_delta"] for row in selected],
            width,
            yerr=[100 * row["delta_ci95"] for row in selected],
            capsize=3,
            label=comparison,
            color=color,
        )
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xticks(x, ["1-shot", "3-shot", "5-shot", "variable"])
    ax.set_ylabel("Paired accuracy delta (percentage points)")
    ax.set_title("Paired AR-DUC comparisons on the official test split")
    ax.grid(axis="y", alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "ar_duc_all_paired_comparisons.png", dpi=300)
    plt.close(fig)

    matrix = matrices["AR-DUC_5-shot"]
    normalized = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    np.savetxt(output / "ar_duc_5shot_confusion_matrix.csv", normalized, delimiter=",")
    side = max(8.0, len(names) * .42)
    fig, ax = plt.subplots(figsize=(side, side * .86))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=55, ha="right", fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("AR-DUC 5-shot on AQUA20 official test split")
    fig.colorbar(image, ax=ax, fraction=.046)
    fig.tight_layout()
    fig.savefig(output / "ar_duc_confusion_matrix.png", dpi=300)
    plt.close(fig)

    reliability = reliability_values(test_features, args.tau)
    reliability_summary = [{
        "count": len(reliability),
        "mean": float(np.mean(reliability)),
        "std": float(np.std(reliability, ddof=1)),
        "q05": float(np.quantile(reliability, .05)),
        "median": float(np.median(reliability)),
        "q95": float(np.quantile(reliability, .95)),
    }]
    write_csv(output / "test_reliability_summary.csv", reliability_summary)
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    ax.hist(reliability, bins=30, color="#3182bd", edgecolor="white")
    ax.set_xlabel("Reliability gate r")
    ax.set_ylabel("Number of test images")
    ax.set_title("Agreement-derived AR-DUC reliability on AQUA20")
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "test_reliability_histogram.png", dpi=300)
    plt.close(fig)


def parse_candidates(text):
    values = sorted({float(value.strip()) for value in text.split(",")})
    if not values or values[0] < 0 or values[-1] > 1:
        raise argparse.ArgumentTypeError("alpha candidates must lie within [0, 1]")
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/AQUA20")
    parser.add_argument("--cache", default="cache/mambavision_t_4views.npz")
    parser.add_argument("--output", default="results/aqua20_ar_duc")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--development-episodes", type=int, default=120)
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--queries", type=int, default=5)
    parser.add_argument("--tau", type=float, default=.20)
    parser.add_argument(
        "--alpha-candidates", type=parse_candidates,
        default=parse_candidates("0,0.25,0.5,0.75,1.0"),
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data = Path(args.data)
    dataset = load_dataset("parquet", data_files={
        "train": str(data / "train-00000-of-00001.parquet"),
        "test": str(data / "test-00000-of-00001.parquet"),
    })
    names = list(dataset["train"].features["label"].names)
    merged = concatenate_datasets([dataset["train"], dataset["test"]])
    features, labels = extract_features(
        merged, Path(args.cache), args.batch_size, args.workers
    )
    expected_labels = np.asarray(merged["label"])
    if len(features) != len(merged) or not np.array_equal(labels, expected_labels):
        raise ValueError(
            "The feature cache does not match AQUA20 train+test ordering. "
            "Use a new --cache path to regenerate it."
        )
    boundary = len(dataset["train"])
    train_features, test_features = features[:boundary], features[boundary:]
    train_labels, test_labels = labels[:boundary], labels[boundary:]
    train_classes, train_pools = class_pools(train_labels)
    test_classes, test_pools = class_pools(test_labels)
    expected_classes = list(range(len(names)))
    if train_classes != expected_classes or test_classes != expected_classes:
        raise ValueError(
            "Both official partitions must contain all AQUA20 classes. "
            f"train={train_classes}, test={test_classes}"
        )
    check_pool_sizes(train_pools, names, args.queries)
    check_pool_sizes(test_pools, names, args.queries)

    alpha, selection = select_alpha(
        train_features, train_labels, args.alpha_candidates,
        args.development_episodes, args.queries, args.tau, args.seed,
    )
    print(f"selected alpha={alpha:.3f} on the official training split")
    rows, paired, matrices = evaluate_test(
        test_features, test_labels, names, alpha,
        args.episodes, args.queries, args.tau, args.seed + 1,
    )
    save_outputs(
        Path(args.output), rows, paired, selection, matrices, names, args, alpha,
        train_labels, test_labels, test_features,
    )
    for row in rows:
        print(
            f'{row["method"]:12s} {row["setting"]:22s} '
            f'acc={100*row["accuracy"]:.2f}±{100*row["accuracy_ci95"]:.2f}'
        )
    for row in paired:
        print(
            f'{row["comparison"]:28s} {row["setting"]:22s} '
            f'delta={100*row["mean_accuracy_delta"]:+.2f}±'
            f'{100*row["delta_ci95"]:.2f}'
        )


if __name__ == "__main__":
    main()
