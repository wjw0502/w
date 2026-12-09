"""Run the reviewer-requested DAMP component ablations under one protocol.

Every variant is trained from scratch with the same seed, episode budget,
development episodes, test episodes, support/query counts, and data split.
The script collects only the variant's DAMP-Mamba row into one summary CSV.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


VARIANTS = [
    ("Full DAMP-Mamba", []),
    ("w/o residual adaptation", ["--no-residual-adapters"]),
    ("w/o competitive selection", ["--no-competitive-selection"]),
    ("global prototype only", ["--score-mode", "global"]),
    ("local prototypes only", ["--score-mode", "local"]),
    ("w/o degradation consistency", ["--consistency-weight", "0"]),
]


def slug(name: str) -> str:
    if name == "Full DAMP-Mamba":
        return "full_damp_mamba"
    return (
        name.lower()
        .replace("w/o ", "no_")
        .replace(" ", "_")
        .replace("/", "_")
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-episodes", type=int, default=600)
    parser.add_argument("--development-every", type=int, default=100)
    parser.add_argument("--development-episodes", type=int, default=50)
    parser.add_argument("--eval-episodes", type=int, default=600)
    parser.add_argument("--train-ways", type=int, default=5)
    parser.add_argument("--eval-ways", type=int, default=0)
    parser.add_argument("--queries", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(__file__).resolve().parent
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = []

    for variant, switches in VARIANTS:
        variant_output = output / slug(variant)
        command = [
            sys.executable,
            str(root / "run_damp_mamba.py"),
            "--data", str(Path(args.data).resolve()),
            "--output", str(variant_output),
            "--train-episodes", str(args.train_episodes),
            "--development-every", str(args.development_every),
            "--development-episodes", str(args.development_episodes),
            "--eval-episodes", str(args.eval_episodes),
            "--train-ways", str(args.train_ways),
            "--eval-ways", str(args.eval_ways),
            "--eval-queries", str(args.queries),
            "--batch-size", str(args.batch_size),
            "--workers", str(args.workers),
            "--seed", str(args.seed),
            *switches,
        ]
        print("\n===", variant, "===", flush=True)
        print(" ".join(command), flush=True)
        log_path = output / f"{slug(variant)}.log"
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                cwd=root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="")
                log.write(line)
            return_code = process.wait()
        if return_code:
            raise SystemExit(f"{variant} failed; inspect {log_path}")

        with (variant_output / "test_results.csv").open(encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row["method"] == "DAMP-Mamba":
                    summary.append({"variant": variant, **row})

    summary_path = output / "component_ablation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print("\nReviewer ablation summary:")
    for row in summary:
        print(
            f"{row['variant']:30s} {row['shot']}-shot "
            f"acc={100*float(row['accuracy']):.2f}±{100*float(row['accuracy_ci95']):.2f}"
        )
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
