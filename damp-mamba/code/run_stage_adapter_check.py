"""Compare the stage-wise gated adapter with the identical no-adapter head."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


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
    experiments = [
        ("stage_wise_gated_adapter", []),
        ("without_residual_adapter", ["--no-residual-adapters"]),
    ]
    summary = []

    for name, switches in experiments:
        print(f"\n=== {name} ===", flush=True)
        command = [
            sys.executable, "-u", str(root / "run_damp_mamba.py"),
            "--data", str(Path(args.data).resolve()),
            "--output", str(output / name),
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
        subprocess.run(command, cwd=root, check=True)
        with (output / name / "test_results.csv").open(encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row["method"] == "DAMP-Mamba":
                    summary.append({"variant": name, **row})

    summary_path = output / "stage_adapter_comparison.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    print(f"\nSaved {summary_path}")


if __name__ == "__main__":
    main()
