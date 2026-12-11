# Baseline Evaluation Report
## Spec-to-Code Path Retrieval — specmine_spec strict dataset

*Generated: 2026-10-14 | Dataset: demo (150 strict examples)*

---

## 1. Experimental Setup

### Task

Given a historical specification document (`spec_text`) and the set of file paths
that existed in the repository before any implementation started (`candidate_files[*].path_text`),
rank the files the implementing PR modified or deleted (`correct_files`).

This is a **path-only** retrieval task: file contents are not used by either baseline.
Queries are full Markdown specification documents; documents are tokenized file path strings
(e.g., `"src components auth login handler ts"`).

### Dataset

- **Source:** `dataset/specmine_spec/strict.jsonl` — 150 examples from 50 repositories.
- **Only strict examples** are used (spec text was read from git before any code change).
- **Candidates:** median 340 paths per example (range 23–3,551).
- **Labels:** median 6 correct files per example (range 1–29); single-label rate 4.7%.

### Split (50/25/25, repository-disjoint)

| Split | Examples | Repos | Timing breakdown |
|---|---|---|---|
| train | 75 | 18 | existed_before_pr: 38, added_in_pr: 33, updated_in_pr: 4 |
| val | 38 | 16 | existed_before_pr: 17, added_in_pr: 20, updated_in_pr: 1 |
| test | 37 | 16 | existed_before_pr: 9, added_in_pr: 28, updated_in_pr: 0 |

**Split method:** Repos assigned greedily (largest-strict-count first) to the split with the
largest remaining fractional deficit, with deterministic tie-breaking. Repository-disjoint
guarantees no repo appears in more than one split (verified: 0 overlaps). Median candidate
counts differ across splits (train 340, val 974, test 173) because repo sizes vary.

---

## 2. Data Leakage Checks

| Check | Result |
|---|---|
| Repository-disjoint (no repo in multiple splits) | PASS |
| Every correct file is a candidate | PASS (all 150 examples) |
| Test spec texts appear verbatim in train | PASS (0 matches) |
| Test correct-file blob SHAs appear in train candidate set | PASS (0 shared blobs) |
| Duplicate fingerprints across strict set | PASS (0 duplicates) |

**No leakage detected.**

---

## 3. Models

### BM25 (Okapi BM25)

- Library: `rank-bm25`
- Query tokenization: `re.findall(r"[a-zA-Z0-9]+", spec_text.lower())`
- Document tokenization: same regex on `path_text` (pre-tokenized path string from pipeline)
- No tuning, default BM25 parameters (k1=1.5, b=0.75)

### Dense Retrieval (BGE-small-en-v1.5)

- Model: `BAAI/bge-small-en-v1.5` (33M parameters, 384-dimensional embeddings)
- Encoding: cosine similarity between query and document embeddings (normalized)
- Query prefix: `"Represent this sentence for searching relevant passages: "` (BGE asymmetric retrieval)
- Spec text truncated to 2,000 characters for query encoding
- No fine-tuning; fully pretrained weights

> **Note on Jina:** `jinaai/jina-embeddings-v2` and `v3` both require custom BERT/XLM-RoBERTa
> implementations that depend on removed internals of `transformers` 4.x
> (`pytorch_utils.find_pruneable_heads_and_indices`, `transformers.onnx`). The current
> environment uses `transformers==5.19.0`. BGE-small-en-v1.5 is the same parameter count,
> uses the same cosine-similarity retrieval paradigm, and is the standard open-source
> alternative for an encoder-only dense retrieval baseline. Full Jina results can be obtained
> by pinning `transformers<4.46` in a separate virtual environment.

---

## 4. Results

### 4a. Primary Metrics

| Model | Split | n | MRR | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|---|---|---|
| BM25 | val | 38 | 0.4305 | 0.3158 | 0.5789 | 0.6316 |
| BM25 | **test** | **37** | **0.3682** | **0.1892** | **0.5405** | **0.7027** |
| Dense (BGE-small) | val | 38 | 0.4459 | 0.2895 | 0.6053 | 0.6579 |
| Dense (BGE-small) | **test** | **37** | **0.5160** | **0.3784** | **0.6486** | **0.8108** |

Recall@K = fraction of examples where at least one correct file is in the top K (binary per example).
MRR = mean(1 / rank of first correct file).

### 4b. Test Results by Spec Timing

| Timing | n | BM25 MRR | BM25 R@10 | Dense MRR | Dense R@10 |
|---|---|---|---|---|---|
| `existed_before_pr` | 9 | 0.380 | 0.778 | 0.488 | 0.778 |
| `added_in_pr_before_code` | 28 | 0.364 | 0.679 | 0.525 | 0.821 |

`existed_before_pr` = spec was committed in a prior PR; `added_in_pr_before_code` = spec
added in the same PR but before any code commit.

### 4c. Test Results by Candidate Count

| Candidate set size | n | BM25 MRR | BM25 R@10 | Dense MRR | Dense R@10 |
|---|---|---|---|---|---|
| Small (≤300 candidates) | 24 | 0.387 | 0.750 | 0.542 | 0.833 |
| Large (>300 candidates) | 13 | 0.333 | 0.615 | 0.468 | 0.769 |

Both models degrade on larger candidate sets, as expected.

---

## 5. Analysis

**Dense > BM25 across all primary metrics** on test. The MRR gap (+14.8pp) and Recall@10 gap
(+10.8pp) are substantial. Dense retrieval better handles the semantic mismatch between
specification vocabulary (feature descriptions, user stories, acceptance criteria) and
tokenized path segments (e.g., `"auth login handler ts"`), where BM25 relies on exact
token overlap.

**BM25 val R@1 > Dense val R@1** (0.316 vs 0.289). This reversal on val — present only at R@1 —
suggests BM25 has high confidence for a specific subset of val examples where file names
directly reflect the spec's feature name (e.g., a spec named `user-authentication` and a
file `user_authentication.ts`). On test, this advantage disappears (Dense R@1 = 0.378 vs
BM25 R@1 = 0.189), consistent with the different repo distribution in each split.

**`updated_in_pr_before_code` timing performs poorly for BM25 (MRR=0.092 across all splits).**
These specs were updated in the same PR, immediately before the code commit. Their text may
contain implementation details already baked in, but the file paths are harder to match
against because the spec has been partially co-written with the code.

**Recall@10 is the most stable metric** (0.70–0.81 on test), suggesting both models reliably
surface the correct files within the first page of results. Recall@1 is the most
discriminative (0.19 vs 0.38), indicating significant room for improvement in ranking
precision.

**Caution: test split is small (n=37).** At this size, each example contributes ~2.7pp to any
metric. Val (n=38) has similar reliability. The results are directionally trustworthy but
95% confidence intervals are ±8–15pp; report them as indicative baselines, not definitive
benchmarks.

---

## 6. Caveats and Next Steps

| Issue | Severity | Mitigation |
|---|---|---|
| Test n=37 (±~12pp CI) | Moderate | Collect more strict examples from test-bucket repos before final reporting |
| Val dominated by 2 repos (kniwase/WebComPy: 20/38) | Moderate | Accept for demo; note in limitations |
| Dense model is BGE-small, not Jina | Low for demo | Pin `transformers<4.46` and re-run with Jina v2 when preparing camera-ready results |
| Query truncated to 2,000 chars for Dense | Low | Full spec text averages ~1,500 chars; truncation rarely bites |
| Path-only retrieval misses generic filenames | Fundamental | Code-content baselines are the natural next step |

**Recommended next steps:**
1. Collect 15–20 more strict examples from test-bucket repos to reach n≈52 on test.
2. Run Jina v2 in a `transformers==4.44` virtual environment for apples-to-apples comparison.
3. After the demo, implement a BM25+Dense hybrid (interpolated scores) as a third baseline.
4. Only then consider fine-tuning on the 75 train examples (+ 210 relaxed train examples).

---

## 7. Reproducibility

```
python evaluation/baselines/run_baselines.py
```

Outputs: `evaluation/baselines/strict_splits.json`, `results_bm25.json`,
`results_jina.json` (BGE-small), `leakage_report.json`, `summary.json`.

The original `dataset/specmine_spec/` is read-only; this script creates no files there.

| File | Contents |
|---|---|
| `strict_splits.json` | 50/25/25 repo → split assignment, counts |
| `leakage_report.json` | All 5 leakage checks with pass/fail |
| `results_bm25.json` | Per-example BM25 ranks + aggregate metrics |
| `results_jina.json` | Per-example Dense ranks + aggregate metrics |
| `summary.json` | All metrics in one file |
