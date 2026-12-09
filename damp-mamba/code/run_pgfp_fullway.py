"""Prototype-guided foreground pooling for full 20-way AQUA20 evaluation."""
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
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from tqdm import tqdm
from transformers import AutoModel


SETTINGS = ("1-shot", "3-shot", "5-shot", "variable-shot-1-to-5")


class OriginalViewDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.transform = Compose([
            Resize((224, 224)),
            ToTensor(),
            Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset[index]
        return self.transform(row["image"].convert("RGB")), int(row["label"])


def extract_spatial_features(dataset, cache_path, batch_size, workers):
    if cache_path.exists():
        cache = np.load(cache_path)
        return cache["global_features"], cache["local_features"], cache["labels"]

    model = AutoModel.from_pretrained(
        "nvidia/MambaVision-T-1K", trust_remote_code=True
    ).cuda().eval()
    loader = DataLoader(
        OriginalViewDataset(dataset), batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=True,
    )
    global_features, local_features, labels = [], [], []
    with torch.inference_mode():
        for images, target in tqdm(loader, desc="Caching global and 7x7 MambaVision features"):
            output = model(images.cuda(non_blocking=True))
            pooled = F.normalize(output[0].float(), dim=-1)
            final_map = output[1][-1].float()
            if final_map.ndim != 4 or final_map.shape[1] != pooled.shape[1]:
                raise ValueError(
                    f"Unexpected final map {tuple(final_map.shape)} for pooled "
                    f"features {tuple(pooled.shape)}"
                )
            tokens = final_map.flatten(2).transpose(1, 2)
            # Channel-wise normalization approximates the backbone's final token norm
            # and keeps local descriptors comparable under cosine similarity.
            tokens = F.layer_norm(tokens, (tokens.shape[-1],))
            tokens = F.normalize(tokens, dim=-1)
            global_features.append(pooled.cpu().numpy().astype(np.float16))
            local_features.append(tokens.cpu().numpy().astype(np.float16))
            labels.append(target.numpy())
    global_features = np.concatenate(global_features)
    local_features = np.concatenate(local_features)
    labels = np.concatenate(labels)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        global_features=global_features,
        local_features=local_features,
        labels=labels,
    )
    return global_features, local_features, labels


def class_pools(labels, class_count):
    classes = list(range(class_count))
    pools = {class_id: np.flatnonzero(labels == class_id) for class_id in classes}
    missing = [class_id for class_id, indices in pools.items() if len(indices) == 0]
    if missing:
        raise ValueError(f"Missing classes in split: {missing}")
    return classes, pools


def check_pool_sizes(pools, names, queries):
    minimum = queries + 5
    too_small = {names[c]: len(indices) for c, indices in pools.items() if len(indices) < minimum}
    if too_small:
        raise ValueError(f"Classes with fewer than {minimum} images: {too_small}")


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


def build_task_sets(labels, class_count, episodes, queries, seed):
    classes, pools = class_pools(labels, class_count)
    rng = np.random.default_rng(seed)
    tasks = {
        f"{shot}-shot": make_fixed_tasks(pools, classes, shot, queries, episodes, rng)
        for shot in (1, 3, 5)
    }
    tasks["variable-shot-1-to-5"] = make_variable_tasks(
        pools, classes, queries, episodes, rng
    )
    return pools, tasks


def gather(bank, indices):
    index = torch.as_tensor(indices, dtype=torch.long, device=bank.device)
    return bank.index_select(0, index)


def pgfp_support(global_support, local_support, tau, beta):
    """Refine one class prototype with support-guided spatial attention."""
    initial = F.normalize(global_support.float().mean(0), dim=0)
    local = local_support.float()
    similarity = torch.einsum("sld,d->sl", local, initial)
    attention = F.softmax(similarity / tau, dim=-1)
    foreground = torch.einsum("sl,sld->sd", attention, local).mean(0)
    refined = (1.0 - beta) * initial + beta * F.normalize(foreground, dim=0)
    return F.normalize(refined, dim=0)


def pgfp_query_scores(global_query, local_query, prototypes, tau, beta):
    """Create one class-conditional query descriptor per candidate prototype."""
    global_query = F.normalize(global_query.float(), dim=-1)
    local_query = local_query.float()
    similarity = torch.einsum("qld,kd->qkl", local_query, prototypes)
    attention = F.softmax(similarity / tau, dim=-1)
    foreground = torch.einsum("qkl,qld->qkd", attention, local_query)
    foreground = F.normalize(foreground, dim=-1)
    mixed = F.normalize(
        (1.0 - beta) * global_query[:, None, :] + beta * foreground,
        dim=-1,
    )
    return torch.einsum("qkd,kd->qk", mixed, prototypes), attention


def score(global_bank, local_bank, tasks, method, queries, tau, beta, variable, progress):
    n_way = len(tasks[0])
    metrics = []
    matrix = np.zeros((n_way, n_way), dtype=np.int64)
    per_episode_accuracy = []
    iterator = tqdm(tasks, desc=f"{method} {'variable' if variable else 'fixed'}", disable=not progress)
    with torch.inference_mode():
        for task in iterator:
            prototypes, query_indices, target = [], [], []
            for local_label, item in enumerate(task):
                if variable:
                    shot, chosen = item
                else:
                    chosen = item
                    shot = len(chosen) - queries
                support_indices = chosen[:shot]
                support_global = gather(global_bank, support_indices)
                if method == "ProtoNet":
                    class_prototype = F.normalize(support_global.float().mean(0), dim=0)
                else:
                    class_prototype = pgfp_support(
                        support_global, gather(local_bank, support_indices), tau, beta
                    )
                prototypes.append(class_prototype)
                query_indices.extend(chosen[shot:].tolist())
                target.extend([local_label] * queries)
            prototypes = torch.stack(prototypes)
            query_global = gather(global_bank, query_indices)
            if method == "ProtoNet":
                scores = F.normalize(query_global.float(), dim=-1) @ prototypes.T
            else:
                scores, _ = pgfp_query_scores(
                    query_global, gather(local_bank, query_indices), prototypes, tau, beta
                )
            prediction = scores.argmax(1).cpu().numpy()
            target = np.asarray(target)
            accuracy = accuracy_score(target, prediction)
            per_episode_accuracy.append(accuracy)
            metrics.append([
                accuracy,
                f1_score(target, prediction, average="macro", zero_division=0),
            ])
            matrix += confusion_matrix(target, prediction, labels=np.arange(n_way))
    return np.asarray(metrics), np.asarray(per_episode_accuracy), matrix


def select_parameters(global_bank, local_bank, labels, class_count, candidates, episodes, queries, seed):
    _, tasks = build_task_sets(labels, class_count, episodes, queries, seed)
    # A single prespecified 3-shot development protocol limits tuning cost and multiplicity.
    development_tasks = tasks["3-shot"]
    rows = []
    for tau, beta in candidates:
        values, _, _ = score(
            global_bank, local_bank, development_tasks, "PGFP", queries,
            tau, beta, variable=False, progress=False,
        )
        accuracy = float(values[:, 0].mean())
        rows.append({"tau": tau, "beta": beta, "development_accuracy": accuracy})
        print(f"development tau={tau:.3f} beta={beta:.2f} accuracy={100*accuracy:.2f}%")
    best = max(rows, key=lambda row: (row["development_accuracy"], -row["beta"], -row["tau"]))
    return float(best["tau"]), float(best["beta"]), rows


def result_row(setting, method, values, episodes, n_way, tau, beta):
    mean = values.mean(0)
    ci = 1.96 * values.std(0, ddof=1) / np.sqrt(episodes)
    return {
        "setting": setting,
        "n_way": n_way,
        "method": method,
        "selected_tau": tau if method == "PGFP" else "",
        "selected_beta": beta if method == "PGFP" else "",
        "episodes": episodes,
        "accuracy": mean[0],
        "accuracy_ci95": ci[0],
        "macro_f1": mean[1],
        "macro_f1_ci95": ci[1],
    }


def evaluate_test(global_bank, local_bank, labels, class_count, tau, beta, episodes, queries, seed):
    _, tasks = build_task_sets(labels, class_count, episodes, queries, seed)
    rows, paired, matrices = [], [], {}
    saved_tasks = {}
    for setting in SETTINGS:
        variable = setting.startswith("variable")
        episode_accuracy = {}
        for method in ("ProtoNet", "PGFP"):
            values, accuracies, matrix = score(
                global_bank, local_bank, tasks[setting], method, queries,
                tau, beta, variable, progress=True,
            )
            episode_accuracy[method] = accuracies
            matrices[f"{method}_{setting}"] = matrix
            rows.append(result_row(setting, method, values, episodes, class_count, tau, beta))
        delta = episode_accuracy["PGFP"] - episode_accuracy["ProtoNet"]
        paired.append({
            "setting": setting,
            "comparison": "PGFP - ProtoNet",
            "mean_accuracy_delta": delta.mean(),
            "delta_ci95": 1.96 * delta.std(ddof=1) / np.sqrt(episodes),
        })
        saved_tasks[setting] = tasks[setting]
    return rows, paired, matrices, saved_tasks


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def attention_for_example(global_bank, local_bank, task, class_id, queries, tau, beta):
    prototypes = []
    query_indices = []
    for item in task:
        chosen = item
        shot = len(chosen) - queries
        support = chosen[:shot]
        prototypes.append(pgfp_support(
            gather(global_bank, support), gather(local_bank, support), tau, beta
        ))
        query_indices.append(int(chosen[shot]))
    prototypes = torch.stack(prototypes)
    index = query_indices[class_id]
    with torch.inference_mode():
        scores, attention = pgfp_query_scores(
            gather(global_bank, [index]), gather(local_bank, [index]),
            prototypes, tau, beta,
        )
    return index, int(scores.argmax(1).item()), attention[0, class_id].cpu().numpy()


def save_outputs(
    output, rows, paired, selection, matrices, names, args, tau, beta,
    train_labels, test_labels, test_dataset, global_test, local_test, tasks,
):
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "test_results.csv", rows)
    write_csv(output / "test_paired_deltas.csv", paired)
    write_csv(output / "development_parameter_selection.csv", selection)
    counts = [{
        "class_id": class_id,
        "class_name": name,
        "train_images": int(np.sum(train_labels == class_id)),
        "test_images": int(np.sum(test_labels == class_id)),
    } for class_id, name in enumerate(names)]
    write_csv(output / "dataset_split_counts.csv", counts)
    protocol = vars(args).copy()
    protocol.update({
        "selected_tau": tau,
        "selected_beta": beta,
        "class_names": names,
        "selection_protocol": "120 official-train 20-way 3-shot episodes",
        "evaluation_split": "official AQUA20 test",
        "local_feature_shape": [7, 7, 640],
    })
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    x = np.arange(len(SETTINGS))
    width = .34
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for index, method in enumerate(("ProtoNet", "PGFP")):
        selected = [next(row for row in rows if row["setting"] == setting and row["method"] == method) for setting in SETTINGS]
        ax.bar(
            x + (index - .5) * width,
            [100 * row["accuracy"] for row in selected], width,
            yerr=[100 * row["accuracy_ci95"] for row in selected],
            capsize=3, label=method,
        )
    ax.set_xticks(x, ["1-shot", "3-shot", "5-shot", "variable"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("20-way AQUA20 official-test evaluation")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "pgfp_accuracy_comparison.png", dpi=300)
    plt.close(fig)

    values = [100 * row["mean_accuracy_delta"] for row in paired]
    errors = [100 * row["delta_ci95"] for row in paired]
    fig, ax = plt.subplots(figsize=(6.3, 3.7))
    ax.bar(range(4), values, yerr=errors, capsize=4,
           color=["#238b45" if value >= 0 else "#cb181d" for value in values])
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xticks(range(4), ["1-shot", "3-shot", "5-shot", "variable"])
    ax.set_ylabel("Paired accuracy delta (percentage points)")
    ax.set_title("PGFP minus ProtoNet")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(output / "pgfp_paired_delta.png", dpi=300)
    plt.close(fig)

    matrix = matrices["PGFP_5-shot"]
    normalized = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    np.savetxt(output / "pgfp_5shot_confusion_matrix.csv", normalized, delimiter=",")
    side = max(8.0, len(names) * .42)
    fig, ax = plt.subplots(figsize=(side, side * .86))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=55, ha="right", fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("PGFP 5-shot on AQUA20 official test split")
    fig.colorbar(image, ax=ax, fraction=.046)
    fig.tight_layout()
    fig.savefig(output / "pgfp_confusion_matrix.png", dpi=300)
    plt.close(fig)

    example_classes = [1, 6, 12, 18]
    fig, axes = plt.subplots(len(example_classes), 2, figsize=(6.4, 9.0))
    task = tasks["5-shot"][0]
    for row_index, class_id in enumerate(example_classes):
        image_index, predicted, attention = attention_for_example(
            global_test, local_test, task, class_id, args.queries, tau, beta
        )
        original = test_dataset[image_index]["image"].convert("RGB")
        axes[row_index, 0].imshow(original)
        axes[row_index, 0].set_title(f"True: {names[class_id]}", fontsize=9)
        axes[row_index, 0].axis("off")
        axes[row_index, 1].imshow(original)
        axes[row_index, 1].imshow(
            attention.reshape(7, 7), cmap="jet", alpha=.48,
            extent=(0, original.width, original.height, 0), interpolation="bilinear",
        )
        axes[row_index, 1].set_title(f"Prototype attention; pred: {names[predicted]}", fontsize=9)
        axes[row_index, 1].axis("off")
    fig.tight_layout()
    fig.savefig(output / "pgfp_attention_examples.png", dpi=300)
    plt.close(fig)


def parse_float_list(text):
    values = sorted({float(value.strip()) for value in text.split(",")})
    if not values:
        raise argparse.ArgumentTypeError("candidate list cannot be empty")
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/AQUA20")
    parser.add_argument("--cache", default="cache/aqua20_mambavision_t_spatial_7x7.npz")
    parser.add_argument("--output", default="results/aqua20_pgfp")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--development-episodes", type=int, default=120)
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--queries", type=int, default=5)
    parser.add_argument("--tau-candidates", type=parse_float_list, default=parse_float_list("0.05,0.10,0.20"))
    parser.add_argument("--beta-candidates", type=parse_float_list, default=parse_float_list("0.25,0.50,0.75"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if any(value <= 0 for value in args.tau_candidates):
        parser.error("all tau candidates must be positive")
    if any(value < 0 or value > 1 for value in args.beta_candidates):
        parser.error("all beta candidates must lie within [0, 1]")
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
    global_features, local_features, labels = extract_spatial_features(
        merged, Path(args.cache), args.batch_size, args.workers
    )
    expected_labels = np.asarray(merged["label"])
    if len(labels) != len(merged) or not np.array_equal(labels, expected_labels):
        raise ValueError("Spatial cache does not match AQUA20 train+test ordering")
    if local_features.shape[1:] != (49, 640):
        raise ValueError(f"Expected cached local shape [N,49,640], got {local_features.shape}")

    boundary = len(dataset["train"])
    train_labels, test_labels = labels[:boundary], labels[boundary:]
    train_pools, _ = build_task_sets(train_labels, len(names), 1, args.queries, args.seed)
    test_pools, _ = build_task_sets(test_labels, len(names), 1, args.queries, args.seed)
    check_pool_sizes(train_pools, names, args.queries)
    check_pool_sizes(test_pools, names, args.queries)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    global_train = torch.from_numpy(global_features[:boundary]).to(device)
    local_train = torch.from_numpy(local_features[:boundary]).to(device)
    global_test = torch.from_numpy(global_features[boundary:]).to(device)
    local_test = torch.from_numpy(local_features[boundary:]).to(device)
    candidates = [(tau, beta) for tau in args.tau_candidates for beta in args.beta_candidates]
    tau, beta, selection = select_parameters(
        global_train, local_train, train_labels, len(names), candidates,
        args.development_episodes, args.queries, args.seed,
    )
    print(f"selected tau={tau:.3f}, beta={beta:.2f} on official train")
    rows, paired, matrices, tasks = evaluate_test(
        global_test, local_test, test_labels, len(names), tau, beta,
        args.episodes, args.queries, args.seed + 1,
    )
    save_outputs(
        Path(args.output), rows, paired, selection, matrices, names, args,
        tau, beta, train_labels, test_labels, dataset["test"],
        global_test, local_test, tasks,
    )
    for row in rows:
        print(
            f'{row["method"]:9s} {row["setting"]:22s} '
            f'acc={100*row["accuracy"]:.2f}±{100*row["accuracy_ci95"]:.2f}'
        )
    for row in paired:
        print(
            f'{row["comparison"]:20s} {row["setting"]:22s} '
            f'delta={100*row["mean_accuracy_delta"]:+.2f}±{100*row["delta_ci95"]:.2f}'
        )


if __name__ == "__main__":
    main()
