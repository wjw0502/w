# Wen Wu — Few-Shot Learning Research

Hi, I'm **Wen Wu**, an undergraduate student in Computer Science at Northeastern University (Qinhuangdao), China.

My research is about **few-shot image classification**: how a model can learn to recognise new visual categories from only a handful of labelled examples.

## Research interests

- Fine-grained few-shot recognition (birds, flowers, fungi, aircraft, cars and other subordinate-level categories)
- **Many-way evaluation** — how few-shot methods degrade as the candidate set grows from the usual 5-way to tens or hundreds of ways, and how to slow that degradation down
- Frozen vision backbones (e.g. MambaVision) combined with lightweight trainable heads, so adaptation stays cheap
- Two-stage inference: coarse candidate screening over all classes, then fine-grained local re-ranking of the confusable candidates

## This repository

This repository collects code and notes from my research projects.

- Code accompanying my published work will be released here.
- Work that is currently under review is intentionally not included yet; it will appear here once decisions are out.

## Projects

- **[DAMP-Mamba](damp-mamba/)** — few-shot recognition of underwater fish species on AQUA20 / Fish4Knowledge: a frozen MambaVision-T backbone with a trainable multi-scale head (foreground token selection, background suppression, prototype + local Top-K matching). Code, data-preparation scripts and reported result tables included.

## Background

- B.Sc. in Computer Science (in progress), Northeastern University, Qinhuangdao
- Daily tools: Python, PyTorch, Linux, CUDA
- Working language of my research log: Chinese and English

## Contact

- GitHub: [github.com/wjw0502](https://github.com/wjw0502)
- X: [@www8pjq](https://x.com/www8pjq)
