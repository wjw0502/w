# DAMP-Mamba — Few-Shot Recognition of Underwater Fish Species

Code for **DAMP-Mamba**, a few-shot classification method for underwater imagery, evaluated on the AQUA20 benchmark built from Fish4Knowledge.

Underwater photos are a hard case for few-shot learning: colour cast, low contrast and cluttered backgrounds mean the fish often occupies only a small, degraded part of the frame. DAMP-Mamba is designed around exactly that problem.

## Method in brief

- **Frozen backbone**: the official ImageNet-1K pretrained `nvidia/MambaVision-T-1K`; the backbone is never fine-tuned.
- **Trainable multi-scale head** on stage-2/3/4 features, containing:
  - three scale projections and a bottleneck residual adapter;
  - category-competitive foreground token selection;
  - class-specific background suppression;
  - global prototype matching combined with local Top-K matching.
- **Training-only underwater degradation consistency**: degraded views regularise training; unlike dual-view methods, degraded views are never fused at test time.
- Evaluation reuses the same cached features and the same episodes for Raw-ProtoNet, Adapter-ProtoNet and DAMP-Mamba, and reports paired confidence intervals.

## Protocol note

The default configuration trains and evaluates on all AQUA20 classes with few labelled examples per class (a same-class, few-label protocol). A strict class-disjoint few-shot protocol is supported by passing non-overlapping `--train-classes` / test class lists. See `code/UPSTREAM_README.md` for the exact commands.

## Repository layout

- `code/` — model, experiment runners (main method, ablations, ResNet-18 / ViT-B/16 / ProtoNet baselines, robustness checks) and `requirements.txt`
- `data_preparation/` — Fish4Knowledge download and few-shot split preparation scripts
- `reported_results/` — the result tables (CSV, with confidence intervals) reported for this project

Datasets and pretrained weights are not redistributed here; use the preparation scripts and the backbone's official source.

## Status

Research code released for reference. Raw per-episode logs and trained checkpoints are not included.
