# CorrTie

<p align="center">
  <b>Official implementation of<br>
  CorrTie: Correction-aware Tie-breaking for Active Learning with Vision-Language Models</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white">
  <img alt="uv" src="https://img.shields.io/badge/package_manager-uv-DE5FE9">
  <img alt="CLIP" src="https://img.shields.io/badge/backbone-CLIP%20ViT--B%2F16-0A7">
  <img alt="Prompt learner" src="https://img.shields.io/badge/prompt_learner-CoOp-4B8BBE">
</p>

CorrTie is a correction-aware reranking module for active learning with vision-language models. It sits on top of a base query strategy, expands the strategy shortlist, and then breaks selection ties near the acquisition boundary using evidence from previous correction events.

The key idea is simple: samples that resemble previously corrected mistakes should receive extra attention, while the original ordering from the base strategy should still be respected. CorrTie therefore combines:

- the base active learning ranking,
- correction memory from earlier rounds,
- predicted-class quota control near the query boundary.

This repository contains the experiment runner, CorrTie reranker, active learning strategies, CoOp prompt-learning trainer, and YAML configs used to run CorrTie with CLIP-based vision-language models.

## Highlights

- **Official implementation** for CorrTie.
- **Correction-aware reranking** for active learning acquisition.
- **Vision-language active learning** with CLIP-based prompt learning.
- **Supported query strategies:** `random`, `entropy`, `badge`, `cec`, `gcnal`.
- **Supported prompt learner in configs:** `coop`.
- **Project environment:** managed with `uv`.
- **Dataset format:** standard `torchvision.datasets.ImageFolder` train/test folders.

## Repository Layout

```text
CorrTie/
+-- configs/
|   +-- badge/
|   |   +-- coop.yaml
|   +-- cec/
|   |   +-- coop.yaml
|   +-- entropy/
|   |   +-- coop.yaml
|   +-- gcnal/
|   |   +-- coop.yaml
|   +-- random/
|       +-- coop.yaml
+-- scripts/
|   +-- run_experiment.py
+-- src/
|   +-- datasets/
|   +-- engine/
|   +-- models/
|   +-- rerankers/
|   +-- strategies/
+-- main.py
+-- pyproject.toml
+-- uv.lock
```

## Installation

Install `uv` first if it is not available on your machine:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone the repository and install the locked environment:

```bash
git clone <repo-url>
cd CorrTie
uv sync
```

The project requires Python 3.12 or newer. Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`.

## Dataset Preparation

Datasets are loaded with `torchvision.datasets.ImageFolder`. Each dataset root must contain `train` and `test` splits, and each split must contain one folder per class:

```text
datasets/DTD/
+-- train/
|   +-- banded/
|   +-- blotchy/
|   +-- ...
+-- test/
    +-- banded/
    +-- blotchy/
    +-- ...
```

Update the dataset path in the config file:

```yaml
data:
  dataset_name: "DTD"
  root: "datasets/DTD"
```

You can use any ImageFolder-compatible dataset by changing `data.root` and `data.dataset_name`.

## Quick Start

Run CorrTie with random acquisition:

```bash
uv run python scripts/run_experiment.py --config configs/random/coop.yaml
```

Run CorrTie with uncertainty acquisition:

```bash
uv run python scripts/run_experiment.py --config configs/entropy/coop.yaml
```

Run CorrTie with CEC:

```bash
uv run python scripts/run_experiment.py --config configs/cec/coop.yaml
```

Run CorrTie with BADGE or GCN-AL:

```bash
uv run python scripts/run_experiment.py --config configs/badge/coop.yaml
uv run python scripts/run_experiment.py --config configs/gcnal/coop.yaml
```

`main.py` provides the same experiment entry point:

```bash
uv run python main.py --config configs/cec/coop.yaml
```

## Useful Overrides

Any nested YAML value can be overridden from the command line using dot notation.

Use CPU:

```bash
uv run python scripts/run_experiment.py \
  --config configs/cec/coop.yaml \
  --training.device cpu
```

Change annotation budget and number of rounds:

```bash
uv run python scripts/run_experiment.py \
  --config configs/cec/coop.yaml \
  --active_learning.budget_per_round 0.02 \
  --active_learning.num_rounds 5
```

Change dataset path:

```bash
uv run python scripts/run_experiment.py \
  --config configs/cec/coop.yaml \
  --data.dataset_name EuroSAT \
  --data.root datasets/EuroSAT
```

Change CorrTie parameters:

```bash
uv run python scripts/run_experiment.py \
  --config configs/cec/coop.yaml \
  --reranker.expand_ratio 2.0 \
  --reranker.alpha 0.75 \
  --reranker.delta 0.05
```

Change logging interval:

```bash
uv run python scripts/run_experiment.py \
  --config configs/cec/coop.yaml \
  --interval 20
```

## Configuration Guide

Each experiment is controlled by a YAML config:

```yaml
model:
  backbone: "ViT-B/16"
  method: "coop"

training:
  epochs: 200
  batch_size: 32
  learning_rate: 0.002
  device: "cuda:0"

active_learning:
  strategy: "cec"
  num_rounds: 5
  budget_per_round: 0.01

reranker:
  name: "corrtie"
  expand_ratio: 1.5
  alpha: 0.80
  delta: 0.05

data:
  dataset_name: "DTD"
  root: "datasets/DTD"
  seed: 1
```

Available configs:

| Config | Base query strategy | Reranker | Prompt learner |
| --- | --- | --- | --- |
| `configs/random/coop.yaml` | Random | CorrTie | CoOp |
| `configs/entropy/coop.yaml` | Entropy | CorrTie | CoOp |
| `configs/badge/coop.yaml` | BADGE | CorrTie | CoOp |
| `configs/cec/coop.yaml` | CEC | CorrTie | CoOp |
| `configs/gcnal/coop.yaml` | GCN-AL | CorrTie | CoOp |

## CorrTie Options

CorrTie is configured under the `reranker` section:

```yaml
reranker:
  name: "corrtie"
  expand_ratio: 1.5
  alpha: 0.80
  delta: 0.05
```

Main options:

- `expand_ratio`: asks the base strategy for a larger shortlist before reranking.
- `alpha`: balances the base strategy score and correction-aware score.
- `delta`: controls the query-boundary width as a fraction of the budget; `0.05` uses a margin of `max(1, int(0.05 * budget))`.

## Acknowledgements

This implementation builds on CLIP-style vision-language representations, prompt learning with CoOp, and active learning strategies including entropy sampling, BADGE, CEC, and GCN-AL.
