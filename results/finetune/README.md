# Fine-tuning results: Jina v2 for spec → file-path retrieval

Code: [`evaluation/finetune/`](../../evaluation/finetune/). Hardware: Kaggle, one free NVIDIA T4 (16 GB), about 6.5 h per run.

## Setup

| | |
|---|---|
| Model | [`jinaai/jina-embeddings-v2-base-en`](https://huggingface.co/jinaai/jina-embeddings-v2-base-en), 137M parameters, 8192-token context |
| Variants | train the last 2 encoder layers, the last 4, or all layers |
| Loss | contrastive (InfoNCE, τ = 0.05): each spec is pulled toward its correct files and pushed away from 24 BM25 hard negatives and 8 random negatives |
| Learning rate | 2e-5 (top layers), 5e-6 (all layers); AdamW, weight decay 0.01, 10% warmup, fp16, gradient checkpointing |
| Epochs | up to 4, early stopping with patience 2 |
| Model selection | best epoch and best variant chosen on **validation MRR averaged per repository**; the test set was scored once, at the end |
| Spec length | evaluation reads up to 8192 tokens. In training, the longest specs are shortened automatically on out-of-memory errors (to 6400 tokens for all layers, 7168 for top layers); no spec is dropped |

## Data split (repository-disjoint)

| Split | Strict specs | Repos | Relaxed specs (train only) |
|---|---:|---:|---:|
| Train | 1,692 | 389 | 3,028 |
| Val | 462 | 100 | – |
| Test | 174 | 71 | – |

The test set is the team's v2 test split, unchanged. Newly collected data went only into train and val.

## Test results (174 specs, 71 repos)

| Model | MRR | R@1 | R@5 | R@10 | nDCG@10 | MRR per repo |
|---|---:|---:|---:|---:|---:|---:|
| Jina v2, pretrained | 0.375 | 0.247 | 0.517 | 0.690 | 0.240 | 0.363 |
| Last 2 layers | 0.523 | 0.379 | 0.736 | 0.845 | 0.359 | 0.549 |
| Last 4 layers | 0.547 | 0.397 | 0.741 | 0.897 | 0.383 | 0.532 |
| **All layers (final)** | **0.573** | **0.443** | 0.736 | 0.879 | **0.384** | **0.573** |

### Against the pretrained baselines (the same 37 baseline test specs)

| Model | MRR | R@1 | R@5 | R@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.368 | 0.189 | 0.541 | 0.703 |
| BGE-small-en-v1.5, pretrained | 0.516 | 0.378 | 0.649 | 0.811 |
| Jina v2, pretrained | 0.456 | 0.324 | 0.595 | 0.784 |
| **Jina v2, all layers fine-tuned** | **0.560** | **0.432** | **0.730** | **0.919** |

With 37 specs, a single spec moves MRR by about 2.7 points, so the gain over BGE-small is indicative only. The gain over pretrained Jina holds on the full 174-spec test set.

> The test numbers were produced on Kaggle with `evaluate_model.py` and recorded in the project's results report; the per-example test JSON stayed in the Kaggle session. The training logs below are the original files.

## Training curves

![Validation MRR by epoch](val_mrr_by_epoch.png)

Validation MRR (per-repo average) by epoch. Epoch 0 is the pretrained model, which every run must beat for a checkpoint to be saved.

| Epoch | All layers | Last 4 layers | Last 2 layers |
|---|---:|---:|---:|
| 0 (pretrained) | 0.402 | 0.402 | 0.402 |
| 1 | 0.597 | 0.568 | 0.561 |
| 2 | 0.604 | 0.592 | **0.589** |
| 3 | **0.623** | 0.600 | 0.576 |
| 4 | 0.616 | **0.601** | 0.580 |

Bold marks the epoch that was kept. Trainable parameters: 137.4M (all), 37.8M (last 4), 18.9M (last 2).

Raw logs (arguments, per-epoch metrics, timing, out-of-memory retries):
[`full_final_train_log.json`](full_final_train_log.json) ·
[`top4_final_train_log.json`](top4_final_train_log.json) ·
[`top2_final_train_log.json`](top2_final_train_log.json)

## Findings

- Fine-tuning adds about 20 MRR points on test, and the share of specs with a correct file ranked first nearly doubles (25% → 44%).
- Training more layers works better (2 < 4 < all), though on recall the gap between 4 and all layers is small.
- More data helped: with about 300 training specs the same model reached 0.450 MRR on the baseline test specs; with the full data it reaches 0.560.
- Validation and test agree on the ranking of the variants.

## Limitations

- Relevance labels come from pull-request co-changes, which are noisy: a PR can touch files unrelated to the spec.
- Retrieval uses file paths only, not file contents.
- The longest training specs had to be shortened to fit a 16 GB GPU.
