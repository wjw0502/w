# AQUA20 MambaVision few-shot experiment

Time-boxed experiment package for ICECAI 2026. The backbone is the official
ImageNet-1K pretrained `nvidia/MambaVision-T-1K`. The full-way experiments are
training-free: MambaVision is frozen, and each episode uses only the sampled
support labels to build prototypes. Results must come from the generated CSVs.

## DAMP-Mamba trainable extension

`run_damp_mamba.py` is the v12 extension. It freezes the pretrained
MambaVision-T backbone but trains a compact multi-scale head on stage-2/3/4
features. The head contains:

- three scale projections and a bottleneck residual adapter;
- category-competitive foreground token selection;
- class-specific background suppression;
- global prototype and local Top-K matching;
- training-only underwater degradation consistency.

Unlike DUC, degraded views are never fused at test time. The evaluation uses
the same cached test features and the same episodes for Raw-ProtoNet,
Adapter-ProtoNet, and DAMP-Mamba, then reports paired confidence intervals.

Run a short smoke experiment first:

```bash
python test_damp_mamba_core.py

python run_damp_mamba.py \
  --data data/AQUA20 \
  --output results/aqua20_damp_smoke \
  --train-episodes 100 \
  --development-every 50 \
  --development-episodes 10 \
  --eval-episodes 50 \
  --workers 4
```

Run the intended full-way experiment:

```bash
python run_damp_mamba.py \
  --data data/AQUA20 \
  --output results/aqua20_damp_fullway \
  --train-episodes 1200 \
  --eval-ways 0 \
  --eval-episodes 600 \
  --eval-queries 5
```

The default train and evaluation class lists both use all AQUA20 classes. This
is a same-class few-label recognition protocol. Do not describe it as novel-
class generalization. For a strict class-disjoint five-way protocol, pass
non-overlapping lists. For example:

```bash
python run_damp_mamba.py \
  --data data/AQUA20 \
  --output results/aqua20_damp_novel \
  --train-classes 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14 \
  --eval-classes 15,16,17,18,19 \
  --train-ways 5 --eval-ways 5
```

The exact class split should be prespecified and reported. If images originate
from videos, split by video or track before episodic sampling to prevent
near-duplicate frames crossing support and query sets.

Important output files:

- `best_damp_mamba.pt`: development-selected adapter checkpoint;
- `training_history.csv`: losses and development accuracy;
- `test_results.csv`: accuracy, macro-F1, and 95% confidence intervals;
- `test_paired_deltas.csv`: paired DAMP improvements over both baselines;
- `damp_accuracy_comparison.png` and `damp_paired_delta.png`: paper figures;
- `protocol.json`: complete experiment settings and class lists.

## Mainstream backbone comparison

`run_mainstream_backbone_baselines.py` evaluates frozen ImageNet-pretrained
ResNet-50, Swin-T, ConvNeXt-T, and ViT-B/16 with the same official-AQUA20
20-way ProtoNet episodes. It is for the external-baseline main table, whereas
Raw-ProtoNet, Adapter-ProtoNet, and DAMP-Mamba belong in the ablation table.

```bash
python run_mainstream_backbone_baselines.py \
  --data data/AQUA20 \
  --output results/aqua20_mainstream_baselines \
  --episodes 600 --queries 5 --shots 1,3,5 \
  --batch-size 32 --workers 8
```

The script downloads the torchvision ImageNet weights on its first run and
writes `mainstream_baseline_results.csv` and
`mainstream_baseline_comparison.png` under its output directory.

## Verified GPU environment

- Python 3.10
- PyTorch 2.6.0+cu124
- CUDA runtime 12.4
- mamba-ssm 2.2.4 (cu12, torch 2.6, cxx11abiFALSE, cp310 wheel)
- NVIDIA RTX 4090 24 GB

## Dataset files

## v16 stage-wise adapter check

The v16 reviewer package replaces the post-fusion residual adapter with one
zero-initialized, gated bottleneck adapter per projected MambaVision stage.
The first experiment should compare this revised full head with the same head
run using `--no-residual-adapters`; use the same seed and episode budget.

Download these public AQUA20 parquet files into `data/AQUA20/`:

- `train-00000-of-00001.parquet`
- `test-00000-of-00001.parquet`

Source: https://huggingface.co/datasets/taufiktrf/AQUA20

## Large second dataset

The official Fish4Knowledge recognition data contain 27,370 images in 23
classes (about 511 MB). Download and extract it:

```bash
python download_fish4knowledge.py --output data/Fish4Knowledge
find data/Fish4Knowledge/extracted -maxdepth 3 -type d | head -40
```

Pass `--data` to the directory whose direct children are the 23 class folders.

## Full-way experiments

AQUA20, all 20 classes, 5 query images per class:

```bash
python run_fullway_multidataset.py \
  --dataset aqua20 --dataset-name AQUA20 \
  --data data/AQUA20 \
  --cache cache/aqua20_mambavision_t_full_4views.npz \
  --output results/aqua20_fullway \
  --episodes 600 --queries 5
```

Fish4Knowledge, all 23 classes (replace the example image-root if necessary):

```bash
python run_fullway_multidataset.py \
  --dataset imagefolder --dataset-name Fish4Knowledge \
  --data data/Fish4Knowledge/extracted \
  --cache cache/fish4knowledge_mambavision_t_full_4views.npz \
  --output results/fish4knowledge_fullway \
  --episodes 600 --queries 5 --seed 2028
```

Each command runs ProtoNet, Uniform-MV, and DUC-ProtoNet for 1-, 3-, 5-shot
and variable-shot episodes, then writes accuracy/F1 tables, paired confidence
intervals, an accuracy chart, a paired-delta chart, and a normalized confusion
matrix. The dataset may contain many images, but an episode exposes only K
labeled supports per class; the remaining images form a changing sampling pool.

## Adaptive residual DUC with split-safe parameter selection

This experiment keeps the original descriptor as the anchor and admits only a
reliability-gated residual from the three degradation-style views. It selects
the residual coefficient from a five-value grid on 120 episodes sampled from
the official AQUA20 training partition, then reports 600 fresh episodes from
the official test partition. The cached features are reused if they were built
from AQUA20 train followed by test in the existing scripts.

```bash
python run_ar_duc_fullway.py \
  --data data/AQUA20 \
  --cache cache/mambavision_t_4views.npz \
  --output results/aqua20_ar_duc \
  --development-episodes 120 \
  --episodes 600 \
  --queries 5
```

The script evaluates ProtoNet, Uniform-MV, DUC-ProtoNet, and AR-DUC on exactly
the same test episodes. Do not claim an improvement unless the paired AR-DUC
confidence interval is above zero in the generated `test_paired_deltas.csv`.
The table also reports AR-DUC against the original DUC and uniform multi-view
fusion, allowing a conservative-fusion claim even when AR-DUC merely matches
the single-view ProtoNet baseline.

## Prototype-guided foreground pooling (PGFP)

PGFP uses the frozen MambaVision-T final 7x7 feature map. A class prototype
computed from the episode support images guides spatial softmax pooling for
both supports and class-conditional queries. The official training partition
selects spatial temperature and residual mixing strength using 120 fixed
20-way 3-shot episodes. The official test partition is evaluated on 600 fresh
episodes per setting.

```bash
python run_pgfp_fullway.py \
  --data data/AQUA20 \
  --cache cache/aqua20_mambavision_t_spatial_7x7.npz \
  --output results/aqua20_pgfp \
  --development-episodes 120 \
  --episodes 600 \
  --queries 5
```

The first run creates an approximately 500 MB spatial-feature cache. Outputs
include paired ProtoNet comparisons, a normalized confusion matrix, and
prototype-guided attention overlays. Claims must follow the generated paired
confidence intervals rather than the point estimates alone.
