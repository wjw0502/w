"""Variable-shot evaluation using the cached MambaVision features.

Each 5-way episode assigns support counts 1,2,3,4,5 once each to the five
classes in a random order. This keeps class contribution balanced while making
the support set intentionally imbalanced.
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from run_mamba_fewshot import (
    TEST_CLASSES, aggregate_queries, prototype,
)


def evaluate_variable(features, labels, episodes, queries, tau, seed):
    pools = {c: np.flatnonzero(labels == c) for c in TEST_CLASSES}
    rng = np.random.default_rng(seed)
    sampled = []
    for _ in range(episodes):
        shot_counts = rng.permutation(np.arange(1, 6))
        task = []
        for class_id, shot in zip(TEST_CLASSES, shot_counts):
            task.append((int(shot), rng.choice(pools[class_id], int(shot) + queries, replace=False)))
        sampled.append(task)

    rows, per_method = [], {}
    for method in ("ProtoNet", "Uniform-MV", "DUC-ProtoNet"):
        metrics = []
        for task in sampled:
            protos, queries_x, queries_y = [], [], []
            for local_label, (shot, chosen) in enumerate(task):
                protos.append(prototype(features[chosen[:shot]], method, tau))
                queries_x.append(features[chosen[shot:]])
                queries_y.extend([local_label] * queries)
            p = torch.stack(protos)
            q = aggregate_queries(np.concatenate(queries_x), method, tau)
            pred = (q @ p.T).argmax(1).numpy()
            y = np.asarray(queries_y)
            metrics.append([
                accuracy_score(y, pred), f1_score(y, pred, average="macro"),
                balanced_accuracy_score(y, pred),
            ])
        values = np.asarray(metrics)
        per_method[method] = values[:, 0]
        ci = 1.96 * values.std(0, ddof=1) / np.sqrt(episodes)
        rows.append({
            "method": method, "setting": "5-way variable-shot (1-5)",
            "episodes": episodes, "mean_support_per_class": 3.0,
            "accuracy": values[:, 0].mean(), "accuracy_ci95": ci[0],
            "macro_f1": values[:, 1].mean(), "macro_f1_ci95": ci[1],
            "balanced_accuracy": values[:, 2].mean(), "balanced_accuracy_ci95": ci[2],
        })
    paired = []
    for method in ("Uniform-MV", "DUC-ProtoNet"):
        delta = per_method[method] - per_method["ProtoNet"]
        paired.append({
            "comparison": f"{method} - ProtoNet", "mean_accuracy_delta": delta.mean(),
            "delta_ci95": 1.96 * delta.std(ddof=1) / np.sqrt(episodes),
        })
    return rows, paired


def save(rows, paired, output):
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("variable_shot_results.csv", rows), ("variable_shot_paired_deltas.csv", paired)):
        with (output / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader(); writer.writerows(data)
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    x = np.arange(len(rows))
    ax.bar(x, [100 * r["accuracy"] for r in rows],
           yerr=[100 * r["accuracy_ci95"] for r in rows], capsize=4,
           color=["#1f77b4", "#8c564b", "#ff7f0e"])
    ax.set_xticks(x, [r["method"] for r in rows]); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100); ax.set_title("5-way variable-shot recognition on AQUA20")
    ax.grid(axis="y", alpha=.25); fig.tight_layout()
    fig.savefig(output / "variable_shot_accuracy.png", dpi=300); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="cache/mambavision_t_4views.npz")
    parser.add_argument("--output", default="results/mambavision_t")
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--queries", type=int, default=10)
    parser.add_argument("--tau", type=float, default=.20)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    cached = np.load(args.cache)
    rows, paired = evaluate_variable(cached["features"], cached["labels"], args.episodes, args.queries, args.tau, args.seed)
    save(rows, paired, Path(args.output))
    for row in rows:
        print(f'{row["method"]:12s} acc={100*row["accuracy"]:.2f}±{100*row["accuracy_ci95"]:.2f}')
    for row in paired:
        print(f'{row["comparison"]:28s} delta={100*row["mean_accuracy_delta"]:+.2f}±{100*row["delta_ci95"]:.2f}')


if __name__ == "__main__":
    main()
