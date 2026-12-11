# Data Collection Guide
## SCREm — Spec-to-Code Traceability Dataset

This guide explains how the dataset was built from scratch, what each script does,
how to reproduce it, and what decisions were made at each step.

The full pipeline takes approximately **8–10 hours** with a GitHub PAT (rate-limited
to 5,000 requests/hour). All steps are resumable: interrupt and re-run at any point.

---

## Prerequisites

### 1. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. SpecMine source data

The pipeline reads PR metadata from SpecMine v1.1. Clone it and set its path:

```bash
git clone https://github.com/shyamagarwal13/specmine-official ~/specmine-official
export SCREM_SPECMINE_ROOT="$HOME/specmine-official"
python3 evaluation/config.py --source specmine
```

Set `SCREM_SPECMINE_ROOT` to the directory containing `data/` and
`specs.jsonl.gz`. If unset, scripts use `specmine-official/` in this project.
No source-code edits are needed. This input is separate from
`SCREM_DATASET_ROOT`, which points to the derived SCREm dataset for baselines.

### 3. GitHub Personal Access Token

```bash
export GITHUB_TOKEN=ghp_your_token_here
```

The token needs `public_repo` read scope. It is **never logged or stored** —
the pipeline only uses it for the GitHub REST API (PR metadata and git operations).
Rate limit: 5,000 requests/hour; the pipeline sleeps and resumes automatically.

---

## Overview of the Pipeline

```
SpecMine Parquet
      │
      ▼
1. sample_pilot.py          ──► pilot_sample.json        (50 PRs, seed 20261011)
      │
      ▼
2. run_pilot.py             ──► data_cache/records/pilot/     (50 JSON records)
      │
      ▼
3. sample_expanded.py       ──► expanded_sample.json     (450 PRs, seed 20261014)
      │
      ▼
4. collect_expanded.py      ──► data_cache/records/expanded/  (450 JSON records)
      │
      ▼
5. assemble_expanded.py     ──► dataset/expanded_500/         (PR-level dataset)
      │
      ▼
6. collect_siblings.py      ──► data_cache/records/siblings/  (223 sibling records)
      │
      ▼
7. build_spec_level.py      ──► dataset/specmine_spec/        (spec-level dataset)
```

---

## Step-by-Step Instructions

### Step 1 — Sample the pilot (50 PRs)

```bash
python3 evaluation/sample_pilot.py
```

**What it does:**  
Queries SpecMine's `pull_requests` and `spec_files` tables to find PRs that
(a) touch a specification file, (b) are merged, and (c) pass the metadata
pre-filter (not docs/ci/style, independent link evidence in title or branch).
Stratified by three spec categories and sampled with seed `20261011`.

**Output:** `evaluation/pilot_sample.json`

**Strata and counts:**

| Stratum | Population | Sampled |
|---|---|---|
| `pre_existing_change_spec` | 340 | 20 |
| `added_in_pr` | 1,931 | 20 |
| `living_spec` | 114 | 10 |

---

### Step 2 — Collect pilot records (needs GITHUB_TOKEN)

```bash
python3 evaluation/run_pilot.py
```

**What it does:**  
For each of the 50 pilot PRs, calls `build_example()` from `specmine_pipeline.py`.
That function:
1. Fetches PR metadata from GitHub API (title, base/head SHAs, merge status).
2. Clones/fetches the repo into `data_cache/repos/<repo>.history` (blob-less) and
   `data_cache/repos/<repo>.snap` (shallow at the relevant commits).
3. Computes the merge-base (`pre_change_commit`) — the repository snapshot before
   any implementation started.
4. Reads the spec text from git at the parent of the first code-touching commit.
5. Lists all eligible code files at `pre_change_commit` (candidates).
6. Labels modified/deleted existing files as ground truth.
7. Classifies as `strict` (spec read before code) or `relaxed` (spec alongside code).

**Output:** `data_cache/records/pilot/<repo>__<pr>.json` (one file per PR)

Resumable: already-collected records are skipped on re-run.

---

### Step 3 — Sample the expansion (450 PRs)

```bash
python3 evaluation/sample_expanded.py
```

**What it does:**  
Same metadata filter as the pilot but uses seed `20261014`, cap of **15 PRs per
repository per stratum**, and excludes the 50 pilot PRs.

**Output:** `evaluation/expanded_sample.json`

**Population available after pilot exclusion:**

| Stratum | Population |
|---|---|
| `added_in_pr` | 1,931 |
| `pre_existing_change_spec` | 340 |
| `living_spec` | 114 |
| **Total eligible** | **2,385** |

---

### Step 4 — Collect expansion records (needs GITHUB_TOKEN)

```bash
python3 evaluation/collect_expanded.py [--no-wait]
```

**What it does:** Same `build_example()` pipeline as Step 2, for all 450 expansion PRs.

**Output:** `data_cache/records/expanded/<repo>__<pr>.json`

**Flags:**
- `--no-wait`: stop immediately on rate limit instead of sleeping (useful for CI).

---

### Step 5 — Assemble the PR-level dataset

```bash
python3 evaluation/assemble_expanded.py [--allow-incomplete]
```

**What it does:**
1. Loads all 50 pilot + 450 expansion records.
2. De-duplicates: rejects records whose `(spec_id, spec_text_hash)` pair was
   already accepted, or whose `spec_text` is `None` (pipeline edge case).
3. Assigns a repository-disjoint train/val/test split (70/15/15 on strict counts).
4. Writes `strict.jsonl`, `relaxed.jsonl`, `rejected.jsonl`.
5. Copies blob content from the pilot's `blobs.sqlite` into the new code store.
6. Runs `check_dataset.py` integrity checks and writes `summary.json`.

**Output:** `dataset/expanded_500/`

| File | Count |
|---|---|
| strict.jsonl | 150 |
| relaxed.jsonl | 292 |
| rejected.jsonl | 58 |

**Note:** 3 records with `spec_text=None` (relaxed but unreadable spec) are
re-classified as rejected with reason `null_spec_text`.

---

### Step 6 — Collect sibling PRs (needs GITHUB_TOKEN)

```bash
python3 evaluation/collect_siblings.py [--no-wait]
```

**What it does:**  
Each accepted record in the 500 carries a `merged_prs_touching_this_spec` list from
SpecMine. This step collects the PRs on that list that were *not* in the original 500.
These are "sibling" PRs: other implementations of the same specification.

For each sibling PR, four checks are performed (in order, with early exit):
1. **merged** — GitHub confirms the PR was merged.
2. **independent_link** — spec change-name tokens appear in the PR title or branch name.
3. **feature_pr_type** — PR title is not a docs/ci/style/build commit.
4. **has_non_test_label** — at least one eligible non-test code file was modified or deleted.

Temporal ordering is intentionally **not** checked (siblings may implement the spec
before or after the primary PR — that is the point of the spec-level grouping).

**Output:** `data_cache/records/siblings/<repo>__<pr>.json`

**Results (223 entries in `sibling_manifest.json`):**

| Outcome | Count | % |
|---|---|---|
| Verified | 51 | 22.9% |
| Failed: `independent_link` only | 153 | 68.6% |
| Failed: `feature_pr_type` only | 7 | 3.1% |
| Failed: `feature_pr_type` + `independent_link` | 9 | 4.0% |
| Failed: `has_non_test_label` only | 3 | 1.3% |
| Failed: `merged` | 0 | 0.0% |

The dominant failure mode (89% of failures) is `independent_link` — these are editorial
spec updates, not new implementations.

---

### Step 7 — Build the spec-level dataset

```bash
python3 evaluation/build_spec_level.py [--allow-incomplete]
```

**What it does:**  
Groups PRs by `(repo_name, spec_id)`. For each spec:
- The **primary PR** is the one with the lowest PR number in the accepted set.
- The **candidate set** is fixed at the primary PR's `pre_change_commit` snapshot.
- **Labels** are the union of modified/deleted files across all verified PRs, restricted
  to files that existed at the primary's snapshot (files added by earlier sibling PRs
  are automatically excluded by the intersection).
- Detects `spec_text_changed` when a sibling's spec text at head differs from the
  primary's spec text.
- Assigns the same repository-disjoint split used in expanded_500.

**Key rules:**
- Every label must be a candidate (verified by integrity check).
- Max 30 labels per example (`MAX_LABELS = 30`).
- At least one non-test label required.
- Multi-PR specs: all 25 are `relaxed` (living specs co-edited with code).
- 3 records with `spec_text=None` are reclassified as `rejected`.

**Output:** `dataset/specmine_spec/`

| File | Count |
|---|---|
| strict.jsonl | 150 |
| relaxed.jsonl | 285 |
| rejected.jsonl | 58 |
| unique specs | 435 |
| multi-PR specs | 25 (up to 8 PRs per spec) |

---

## Acceptance Criteria and Classification Rules

### A PR is accepted (strict or relaxed) if ALL of the following hold:

| Check | Description |
|---|---|
| `merged` | GitHub confirms the PR was merged |
| `independent_link` | Spec change-name tokens in PR title or branch (avoids circular reference via commit messages) |
| `feature_pr_type` | Title does not match `docs:|ci:|style:|build:` patterns |
| `has_non_test_label` | At least one non-test code file was modified or deleted |
| `all_labels_in_candidates` | Every labelled file exists in the candidate set |
| `not_error` | No GitHub API or git error |

### Strict vs Relaxed:

- **Strict** — spec text was read from git at the *parent of the first code-touching commit*
  (i.e., the spec existed and was finalized before any code was written in this PR).
  Spec timing: `existed_before_pr` | `added_in_pr_before_code` | `updated_in_pr_before_code`.

- **Relaxed** — spec was committed alongside or after the code in the same PR.
  Spec timing: `added_in_same_commit_as_code` | `added_after_code` | `modified_alongside_code`.

### Rejection reasons (top 8 in final dataset):

| Reason | Count |
|---|---|
| `pre_change_commit_not_before_implementation` | 11 |
| `feature_pr_type` | 10 |
| `has_non_test_label` | 10 |
| `independent_link` | 7 |
| `strict_verification_failed` / `null_spec_text` | 6 |
| GitHub API 404 (repo/PR deleted) | 2 |

---

## Candidate and Label Construction

### Candidates

Every eligible code file in the full git tree at `pre_change_commit`.

**Excluded by `path_rule()`:**
- Documentation folders (`docs/`, `*.md`, `*.rst`, `*.txt`, `*.pdf`)
- Specification folders (`openspec/`, `kiro/specs/`, `*.spec.md`)
- Vendored / generated code (`vendor/`, `node_modules/`, `dist/`, `build/`, `__generated__/`)
- Binary and non-UTF-8 files
- Files larger than 1 MB

Test files (`*test*`, `*spec*`, `*.test.*`) are **kept** but marked `is_test: true`.

Each candidate carries:
- `path` — original file path
- `path_text` — tokenized path (split on `/`, `.`, `-`, `_`; lowercased)
- `blob_sha` — git blob SHA (maps to content in `code_store/blobs.sqlite`)
- `is_test` — boolean

### Labels (ground truth)

Modified or deleted **existing** files from the PR diff.

**Excluded:**
- Added files (status `A`) — did not exist at `pre_change_commit`
- Pure renames (status `R`, similarity 100%) — no code change
- Renames with edits — flagged for manual review in `manual_review` field

**Hard cap:** 30 labels per example (`MAX_LABELS`).

---

## Data Quality Checks

### `check_dataset.py` (run automatically by assemble steps)

Verifies for every accepted example:
- All labels are in the candidate set.
- No duplicate fingerprints.
- No repository appears in multiple splits.
- Blob SHAs resolve in `code_store/blobs.sqlite`.
- Spec text is non-null and non-empty.

### `leakage_report.json` (baselines)

Five additional checks run before evaluation:
- Repository-disjoint splits (no repo in multiple splits).
- All correct files are candidates.
- Test spec texts do not appear verbatim in train.
- No shared blob SHAs between test correct files and train candidate set.
- No duplicate fingerprints.

**Result: 0 errors** in all checks.

---

## Reproducing from Scratch

```bash
# 1. Prerequisites
export GITHUB_TOKEN=ghp_your_token_here
source .venv/bin/activate

# 2. Pipeline (resumable at any step)
python3 evaluation/sample_pilot.py
python3 evaluation/run_pilot.py
python3 evaluation/sample_expanded.py
python3 evaluation/collect_expanded.py          # ~6–8 hours
python3 evaluation/assemble_expanded.py
python3 evaluation/collect_siblings.py          # ~1–2 hours
python3 evaluation/build_spec_level.py

# 3. Baselines
python3 evaluation/baselines/run_baselines.py --no-jina  # BM25 + BGE (~5 min)
evaluation/baselines/jina_venv/bin/python3 \
    evaluation/baselines/run_jina_baseline.py            # Jina (~10 hours, CPU)
```

**Expected outputs after full run:**

| Location | Contents |
|---|---|
| `dataset/expanded_500/` | 150 strict + 292 relaxed + 58 rejected |
| `dataset/specmine_spec/` | 150 strict + 285 relaxed + 58 rejected |
| `dataset/expanded_500/code_store/blobs.sqlite` | 135,089 source-code blobs (~1 GB) |
| `evaluation/baselines/summary.json` | BM25 / BGE / Jina metrics |

---

## Configuring the Dataset Path

The built dataset is not part of this public repository (see the main README).
After rebuilding it with the steps above, point to the directory directly
containing `specmine_spec/`, `expanded_500/`, and `pilot/`:

```bash
export SCREM_DATASET_ROOT=/path/to/dataset
python3 evaluation/config.py --source dataset
```

The baseline scripts and `evaluation/config.py` read this variable. If not set,
they default to `dataset/` inside the repository root.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `GITHUB_TOKEN` auth fails (HTTP 401) | Re-export the token; confirm it starts with `ghp_` or `gho_` |
| Rate limit hit | Script sleeps and resumes automatically; use `--no-wait` to stop instead |
| `upload-pack: not our ref` git error | The commit was force-pushed away from GitHub; the record is saved as rejected |
| `null_spec_text` rejection | Spec file existed before the PR but could not be read at the parent commit (deleted or moved in git history); unusable for retrieval |
| `Jina transformers incompatibility` | Use `requirements_jina.txt` in a separate venv (transformers==4.45.2); see README |
| Integrity errors after assemble | Run `python3 evaluation/check_dataset.py dataset/specmine_spec/` to diagnose |
