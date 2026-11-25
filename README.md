# Resource-Aware Data Selection for PEFT of Small Language Models

- **Course** — ITM-390: Machine Learning, American University of Phnom Penh
- **Author** — HANG Sothrithisak (Student ID: 2024238)
- **Instructor** — Professor Kuntha Pin

## Overview

This study fine-tuned `Qwen/Qwen3-0.6B-Base` with LoRA (`r=8`, `alpha=16`, `q_proj`/`v_proj`, FP16, one epoch) on an NVIDIA RTX 2060 Max-Q (6 GB VRAM). Each run used a target token budget of 598,686 input tokens (about 2,500 examples). The official GSM8K test evaluation covered nine fine-tuned runs and the untouched base model, yielding 13,190 predictions.

![Training and Evaluation Pipeline](figures/01_training_evaluation_pipeline.png)

## Datasets and Splits

| Data | Size | Purpose |
| --- | ---: | --- |
| Audited GSM-origin MetaMathQA candidate pool | 50,000 examples | Source for all three training selectors |
| Query split from GSM8K train | 64 question families | Target queries for Adapted RDS+ |
| Development split from GSM8K train | 256 question families | Development evaluation |
| Official GSM8K test split | 1,319 questions | Final held-out evaluation |

The query and development families are disjoint. Derivatives of both sets were excluded from the candidate pool. The study used zero few-shot demonstrations.

## Results

Test accuracy for each fine-tuned method is the mean ± sample standard deviation in percentage points (pp) across three seeds.

| Method | Test accuracy | Test by seed (A / B / C) | Dev accuracy | Selection | Training | Total (Sel + Train) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Untouched Base | 6.52% (86/1,319) | — | — | — | — | — |
| Random | 56.84% ± 1.34 pp | 55.95% / 56.18% / 58.38% | 67.32% | 1.5 min | 29.8 min | 31.9 min |
| MiniLM Coverage | 56.96% ± 1.67 pp | 55.34% / 58.68% / 56.86% | 67.84% | 8.3 min | 29.8 min | 38.5 min |
| Adapted RDS+ | 55.70% ± 0.09 pp | 55.80% / 55.65% / 55.65% | 62.37% | 24.9 min | 32.1 min | 57.4 min |

The total includes training setup and saving. See the [official test summary](results/official_test_summary.json) and [per-run metrics](results/runs/).

![Official GSM8K Test Accuracy](figures/02_official_accuracy.png)

![Accuracy vs. Runtime Frontier](figures/03_accuracy_runtime_frontier.png)

![Selection and Training Runtime Breakdown](figures/04_runtime_breakdown.png)

![Development vs. Official Test Accuracy](figures/05_dev_vs_test.png)

## Repository Structure

- `demo.py` replays a saved test example, shows the results table, and compares selection examples stored in `demo_samples.json`.
- `src/itm390/` contains data auditing, selection, training, and evaluation code. The main modules are listed below.
- `tests/` contains the automated test suite.
- `results/` contains evaluation summaries and per-run metrics.
- `figures/` contains the pipeline diagram and result plots.

| File in `src/itm390/` | Purpose |
| --- | --- |
| `sources.py`, `audit.py` | Verify pinned dataset files and screen questions for leakage |
| `selection.py` | Seeded Random ordering and token-budget prefix selection |
| `minilm_coverage.py` | Cluster question embeddings and cycle through clusters |
| `rds_plus.py` | Rank candidates by similarity to target queries and cycle through queries |
| `primary.py`, `nine_run.py` | Configure and run the LoRA comparison |
| `evaluation_protocol.py`, `official_test.py` | Score exact numeric matches and run the held-out evaluation |

Raw datasets, model weights, and LoRA adapters are excluded from Git.

## Run the Demo

From the repository root, use Python 3.12:

```sh
python demo.py
python demo.py --no-pause

```

The first command pauses between sections. The second prints all three at once. Both use saved text from `demo_samples.json` and require only the Python standard library.

## Run the Tests

With Python 3.12 active, run these commands from the repository root:

```sh
pip install -e ".[dev,audit]"
pip install numpy torch
pytest -q

```

The full test suite includes CPU-only NumPy and PyTorch checks.
