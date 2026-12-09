"""Run DAMP-Mamba ablations in the paper's bottom-up construction order.

The table begins with frozen raw MambaVision ProtoNet and then adds the
multi-scale residual adaptation head, local prototype matching, class-
competitive selection, and finally the training-only degradation consistency
objective. Every trainable stage is trained from scratch with an identical
protocol; output from the child process is unbuffered for live progress.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


STAGES = [
    ("+ Multi-scale residual adaptation", ["--score-mode", "global", "--consistency-weight", "0"]),
    ("+ Local prototype matching", ["--no-competitive-selection", "--consistency-weight", "0"]),
    ("+ Competitive token selection", ["--consistency-weight", "0"]),
    ("+ Degradation consistency (Full DAMP-Mamba)", []),
]


def slug(name: str) -> str:
    return (
        name.lower()
        .replace("+ ", "")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
        .replace(" ", "_")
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


def read_rows(path: Path, method: str):
    with path.open(encoding="utf-8-sig") as handle:
        return [row for row in csv.DictReader(handle) if row["method"] == method]


def main():
    args = parse_args()
    root = Path(__file__).resolve().parent
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    raw_added = False

    for stage, switches in STAGES:
        stage_output = output / slug(stage)
        command = [
            sys.executable, "-u", str(root / "run_damp_mamba.py"),
            "--data", str(Path(args.data).resolve()),
            "--output", str(stage_output),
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
        print(f"\n=== {stage} ===", flush=True)
        subprocess.run(command, cwd=root, check=True)
        results_path = stage_output / "test_results.csv"

        if not raw_added:
            summary.extend({"variant": "Raw MambaVision ProtoNet", **row}
                           for row in read_rows(results_path, "Raw-ProtoNet"))
            raw_added = True
        summary.extend({"variant": stage, **row}
                       for row in read_rows(results_path, "DAMP-Mamba"))

    summary_path = output / "additive_ablation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    print(f"\nSaved {summary_path}")


if __name__ == "__main__":
    main()
