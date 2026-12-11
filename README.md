# SCREm: Spec-to-Code Retrieval with Fine-Tuned Embeddings

**Given a software specification, find the existing code files that will need to change.**

SCREm is a team project for CSE 676 Deep Learning at the University at Buffalo (Fall 2026, Team 10). We built a dataset of specification → code-file links from real GitHub history, evaluated retrieval baselines on it, and fine-tuned a transformer embedding model that clearly beats them.

**Headline result:** fine-tuning all layers of Jina Embeddings v2 (137M parameters) on a free Kaggle T4 raises test MRR from **0.375 to 0.573**. The share of specs whose top-ranked file is correct goes from 25% to 44%, and a correct file lands in the top 10 for 88% of specs (was 69%).

![Validation MRR by epoch](results/finetune/val_mrr_by_epoch.png)

---

## The task

AI coding tools (GitHub Spec Kit, OpenSpec, Kiro) start from a written spec. When a spec changes, someone has to find the code that implements it. We frame this as **repository-local retrieval**:

- **Query:** a specification document (Markdown), taken *before* any implementation code was written.
- **Candidates:** every code file in the repository at the commit before the change.
- **Relevant files:** the existing files that the implementing pull request modified or deleted.
- **Representation:** each file is represented by its path split into words (`src/hooks/useReadmeFetch.ts` → `src hooks use readme fetch ts`). File contents are not used.

Splits are **repository-disjoint**: test repositories are never seen in training.

## Results

Test set: 174 specs from 71 unseen repositories.

| Model | MRR | Recall@1 | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Jina v2, pretrained | 0.375 | 0.247 | 0.517 | 0.690 | 0.240 |
| Jina v2, last 2 layers fine-tuned | 0.523 | 0.379 | 0.736 | 0.845 | 0.359 |
| Jina v2, last 4 layers fine-tuned | 0.547 | 0.397 | 0.741 | 0.897 | 0.383 |
| **Jina v2, all layers fine-tuned** | **0.573** | **0.443** | 0.736 | 0.879 | **0.384** |

Against the pretrained baselines, on the 37 test specs of the original baseline split:

| Model | MRR | Recall@1 | Recall@10 |
|---|---:|---:|---:|
| BM25 | 0.368 | 0.189 | 0.703 |
| BGE-small-en-v1.5, pretrained | 0.516 | 0.378 | 0.811 |
| Jina v2, pretrained | 0.456 | 0.324 | 0.784 |
| **Jina v2, all layers fine-tuned** | **0.560** | **0.432** | **0.919** |

Full setup, per-epoch curves, raw training logs and caveats: [`results/finetune/`](results/finetune/). Baseline analysis: [`evaluation/baselines/demo_report.md`](evaluation/baselines/demo_report.md). Midterm paper (dataset and baselines): [`docs/midterm_report.pdf`](docs/midterm_report.pdf).

## How the pieces fit together

```mermaid
flowchart LR
    A["SpecMine v1.1<br/>(specs + PR metadata)"] --> B["1. Data pipeline<br/>collect PRs, rebuild git history,<br/>label changed files"]
    B --> C["SCREm dataset<br/>strict / relaxed examples,<br/>repo-disjoint splits"]
    C --> D["2. Baselines<br/>BM25, BGE-small, Jina<br/>(pretrained)"]
    C --> E["3. Fine-tuning<br/>contrastive training of Jina v2<br/>on Kaggle T4"]
    D --> F["Shared evaluation<br/>MRR, Recall@k, nDCG@10"]
    E --> F
```

| Stage | Code | Output |
|---|---|---|
| 1. Data pipeline | `evaluation/specmine_pipeline.py`, `sample_*.py`, `collect_*.py`, `assemble_expanded.py`, `build_spec_level.py`, `check_*.py` | dataset (not redistributed, see below); statistics in `dataset_stats/` |
| 2. Baselines | `evaluation/baselines/`, `evaluation/evaluate.py` | `evaluation/baselines/summary.json`, `results/` |
| 3. Fine-tuning | `evaluation/finetune/` | `results/finetune/` |

## Team and contributions

| Member | Contributions |
|---|---|
| **Antonio Pascarella** | Baseline evaluation (`evaluation/baselines/`): BM25, BGE-small and pretrained Jina v2 on the repository-disjoint split, token-length analysis and the baseline report. Fine-tuning stage (`evaluation/finetune/`): contrastive training of Jina v2 with BM25 hard negatives, top-layer vs full fine-tuning, automatic sequence-length fallback to fit long specs on a 16 GB GPU, per-repository model selection, nDCG@10 and per-repo metrics, final merged train/val/test split with leakage checks, Kaggle training runs and results report. Co-author of the midterm report. |
| **Ishrat Jahan** ([@ISHRAT-JAHAN-T](https://github.com/ISHRAT-JAHAN-T)) | Data collection and labelling pipeline, dataset construction (pilot, expanded set, v3 collection). Co-author of the midterm report. |
| **Nathan Gable** ([@cse-gable](https://github.com/cse-gable)) | Parallel data collection, GitHub token handling and collection health checks; collected part of the v3 data. Co-author of the midterm report. |
| **Jimin Shin** | _TODO: fill in._ Co-author of the midterm report. |

The project was developed in the team's private lab repository. This public repository is a snapshot of the final code and results, shared with the team's agreement. The code in `evaluation/` is exactly the code that was uploaded to Kaggle for the final training runs.

## Repository layout

```
.
├── evaluation/
│   ├── specmine_pipeline.py, sample_*.py, collect_*.py, ...   # 1. data pipeline
│   ├── evaluate.py, test_evaluate.py                          # shared metrics + unit tests
│   ├── baselines/                                             # 2. BM25 / BGE / Jina baselines + results
│   └── finetune/                                              # 3. fine-tuning (train, evaluate, split)
├── dataset_stats/          # dataset statistics (no spec text)
├── results/
│   ├── finetune/           # fine-tuning results, training logs, chart
│   └── pilot_*.json/.md    # pilot baseline results and manual review
├── docs/
│   ├── DATASET.md          # record format of the dataset
│   ├── DATA_COLLECTION_GUIDE.md
│   └── midterm_report.pdf
├── requirements.txt            # data pipeline + BM25/BGE baselines
├── requirements_jina.txt       # separate env for the pretrained Jina baseline
└── requirements_finetune.txt   # fine-tuning (versions used on Kaggle)
```

## Data and models

**Data.** The dataset is derived from [SpecMine v1.1](https://doi.org/10.5281/zenodo.22102779) and contains specification texts from many public repositories under different licenses, so it is not redistributed here. The record format is documented in [`docs/DATASET.md`](docs/DATASET.md), and the full pipeline to rebuild it is in [`docs/DATA_COLLECTION_GUIDE.md`](docs/DATA_COLLECTION_GUIDE.md).

**Models.** The fine-tuned checkpoints (about 550 MB each) are too large for git and are not included.

## Reproducing

### Baselines

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export SCREM_DATASET_ROOT=/path/to/dataset
python3 evaluation/baselines/run_baselines.py --no-jina
```

### Fine-tuning (Kaggle, free T4 GPU)

```bash
pip install -r requirements_finetune.txt
python evaluation/finetune/data.py      # prints split sizes and "leakage check: OK"
python evaluation/finetune/train.py --mode full --patience 2 --epochs 4 --output runs/full_final
python evaluation/finetune/train.py --mode top --top-layers 4 --patience 2 --epochs 4 --output runs/top4_final
python evaluation/finetune/evaluate_model.py --model runs/full_final/best --splits test test_base
```

Each run takes about 6.5 hours on a T4, so run one model per Kaggle session. Step-by-step Kaggle instructions are in [`evaluation/finetune/README.md`](evaluation/finetune/README.md).

## Citation

The dataset is built on SpecMine:

```bibtex
@dataset{specmine_v1_2026,
  author    = {Agarwal, Shyam and Vasilescu, Bogdan},
  title     = {SpecMine: A Large-Scale Corpus of Spec-Driven Development Artifacts},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22102779},
}
```
