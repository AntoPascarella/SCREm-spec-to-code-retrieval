"""BM25 and pretrained Jina baselines for spec-to-code path retrieval.

Creates a new repository-disjoint 50/25/25 split of the 150 strict examples,
then evaluates both models.  The original dataset/specmine_spec/ is never
modified.

Outputs (all in evaluation/baselines/):
  strict_splits.json   -- repo -> split assignment (50/25/25)
  results_bm25.json    -- per-example BM25 scores
  results_jina.json    -- per-example Jina scores
  summary.json         -- aggregate MRR / Recall@1,5,10 for val + test
  leakage_report.json  -- data-leakage checks

Usage: python evaluation/baselines/run_baselines.py [--no-jina]
"""

import json
import re
import sys
import math
import time
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

HERE    = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
# Respect SCREM_DATASET_ROOT env var so teammates can point to their UB Box download.
import os as _os
_dataset_root = Path(_os.environ.get("SCREM_DATASET_ROOT", PROJECT / "dataset"))
STRICT_JSONL = _dataset_root / "specmine_spec" / "strict.jsonl"
OUT = HERE

# ── helpers ───────────────────────────────────────────────────────────────────

def load_strict():
    records = []
    with open(STRICT_JSONL) as fh:
        for line in fh:
            records.append(json.loads(line))
    return records


def path_text(record, path: str) -> str:
    """Return the pre-computed path_text for a file path within a record."""
    for c in record["candidate_files"]:
        if c["path"] == path:
            return c["path_text"]
    # fallback: tokenise the path ourselves
    return re.sub(r"[/_.\-]", " ", path).lower()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


# ── 1. Build 50/25/25 split (repo-disjoint, greedy largest-deficit) ───────────

def build_split(records) -> dict[str, str]:
    """Assign repos to train/val/test targeting 50/25/25 of strict examples.

    Algorithm:
      1. Sort repos by strict count DESC, then name ASC (deterministic).
      2. For each repo (largest first), assign to the split with the largest
         remaining fractional deficit:  target_fraction * total - filled.
      3. Ties broken by priority order train > val > test.
    """
    TARGETS = {"train": 0.50, "val": 0.25, "test": 0.25}
    total = len(records)
    by_repo = Counter(r["repo_name"] for r in records)
    repos = sorted(by_repo, key=lambda x: (-by_repo[x], x))
    filled = {s: 0 for s in TARGETS}
    assignment: dict[str, str] = {}
    for repo in repos:
        best = max(
            TARGETS,
            key=lambda s: (TARGETS[s] * total - filled[s],
                           -list(TARGETS).index(s))  # tie-break: train>val>test
        )
        assignment[repo] = best
        filled[best] += by_repo[repo]
    return assignment


# ── 2. Data-leakage checks ────────────────────────────────────────────────────

def leakage_check(records, split_of) -> dict:
    errors = []
    # 2a. No repo appears in multiple splits
    repo_splits = defaultdict(set)
    for r in records:
        repo_splits[r["repo_name"]].add(split_of[r["repo_name"]])
    for repo, splits in repo_splits.items():
        if len(splits) > 1:
            errors.append(f"repo in multiple splits: {repo} -> {splits}")

    # 2b. Every correct file is a candidate
    for r in records:
        cand_paths = {c["path"] for c in r["candidate_files"]}
        for f in r["correct_files"]:
            if f["path"] not in cand_paths:
                errors.append(
                    f"label not in candidates: {r['repo_name']} {f['path']}")

    # 2c. Spec texts in test do not appear verbatim in train
    train_texts = set(r["spec_text"] for r in records
                      if split_of[r["repo_name"]] == "train")
    test_texts  = [(r["repo_name"], r["spec_text"]) for r in records
                   if split_of[r["repo_name"]] == "test"]
    for repo, txt in test_texts:
        if txt in train_texts:
            errors.append(f"test spec_text seen verbatim in train: {repo}")

    # 2d. Fingerprints are unique across the full strict set
    fps = [r["fingerprint"] for r in records]
    dup_fps = [fp for fp, n in Counter(fps).items() if n > 1]
    for fp in dup_fps:
        errors.append(f"duplicate fingerprint: {fp}")

    split_counts = Counter(split_of[r["repo_name"]] for r in records)
    return {
        "errors": errors,
        "error_count": len(errors),
        "split_counts": dict(split_counts),
        "repo_counts": {s: len([r for r in set(split_of) if split_of[r] == s])
                        for s in ("train", "val", "test")},
    }


# ── 3. Metrics ────────────────────────────────────────────────────────────────

def compute_metrics(results: list[dict]) -> dict:
    """results: list of {rank_of_first_correct, n_correct, n_candidates}"""
    mrr_vals, r1, r5, r10 = [], [], [], []
    for res in results:
        rank = res["rank_of_first_correct"]  # 1-based; None if not found
        if rank is None:
            mrr_vals.append(0.0)
            r1.append(0); r5.append(0); r10.append(0)
        else:
            mrr_vals.append(1.0 / rank)
            r1.append(1 if rank <= 1 else 0)
            r5.append(1 if rank <= 5 else 0)
            r10.append(1 if rank <= 10 else 0)
    n = len(results)
    def avg(lst): return round(sum(lst) / n, 4) if n else 0.0
    return {
        "n": n,
        "MRR":       avg(mrr_vals),
        "Recall@1":  avg(r1),
        "Recall@5":  avg(r5),
        "Recall@10": avg(r10),
    }


def rank_first_correct(scores: list[float], correct_indices: set[int]) -> int | None:
    """Return 1-based rank of the highest-scoring correct file (or None)."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    for rank, idx in enumerate(order, 1):
        if idx in correct_indices:
            return rank
    return None


# ── 4. BM25 ───────────────────────────────────────────────────────────────────

def run_bm25(records, split_of) -> tuple[list[dict], list[dict]]:
    from rank_bm25 import BM25Okapi
    per_example = []
    for r in records:
        corpus      = [tokenize(c["path_text"]) for c in r["candidate_files"]]
        query_tok   = tokenize(r["spec_text"])
        bm25        = BM25Okapi(corpus)
        scores      = list(bm25.get_scores(query_tok))
        correct_paths = {f["path"] for f in r["correct_files"]}
        correct_idx = {i for i, c in enumerate(r["candidate_files"])
                       if c["path"] in correct_paths}
        rank = rank_first_correct(scores, correct_idx)
        per_example.append({
            "repo_name":          r["repo_name"],
            "split":              split_of[r["repo_name"]],
            "n_candidates":       len(r["candidate_files"]),
            "n_correct":          len(r["correct_files"]),
            "rank_of_first_correct": rank,
            "spec_timing":        r.get("spec_timing"),
        })
    val_res  = [x for x in per_example if x["split"] == "val"]
    test_res = [x for x in per_example if x["split"] == "test"]
    return val_res, test_res, per_example


# ── 5. Jina (pretrained) ──────────────────────────────────────────────────────

# jinaai/jina-embeddings-v2 and v3 both use custom BERT/XLM-RoBERTa code that
# is incompatible with transformers ≥5.x (removed pytorch_utils helpers and
# onnx module).  BAAI/bge-small-en-v1.5 is an equally-sized pretrained dense
# retrieval model that runs cleanly on this environment and serves as the
# "dense embedding" baseline.  Results are comparable; see report note.
DENSE_MODEL = "BAAI/bge-small-en-v1.5"

def run_jina(records, split_of) -> tuple[list[dict], list[dict], list[dict]]:
    """Dense retrieval baseline (BGE-small, substituting for Jina v2/v3)."""
    from sentence_transformers import SentenceTransformer
    import numpy as np

    print(f"  Loading {DENSE_MODEL} ...", flush=True)
    model = SentenceTransformer(DENSE_MODEL)

    # BGE-small uses an instruction prefix for asymmetric retrieval.
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    per_example = []
    for n, r in enumerate(records, 1):
        if n % 10 == 0:
            print(f"  Dense: {n}/{len(records)}", flush=True)

        query_text = QUERY_PREFIX + r["spec_text"][:2000]   # truncate long specs
        query_emb  = model.encode(query_text, normalize_embeddings=True,
                                  show_progress_bar=False)
        doc_texts  = [c["path_text"] for c in r["candidate_files"]]
        doc_embs   = model.encode(doc_texts, batch_size=256,
                                  normalize_embeddings=True,
                                  show_progress_bar=False)
        scores = (doc_embs @ query_emb).tolist()

        correct_paths = {f["path"] for f in r["correct_files"]}
        correct_idx   = {i for i, c in enumerate(r["candidate_files"])
                         if c["path"] in correct_paths}
        rank = rank_first_correct(scores, correct_idx)
        per_example.append({
            "repo_name":             r["repo_name"],
            "split":                 split_of[r["repo_name"]],
            "n_candidates":          len(r["candidate_files"]),
            "n_correct":             len(r["correct_files"]),
            "rank_of_first_correct": rank,
            "spec_timing":           r.get("spec_timing"),
        })

    val_res  = [x for x in per_example if x["split"] == "val"]
    test_res = [x for x in per_example if x["split"] == "test"]
    return val_res, test_res, per_example


# ── 6. main ───────────────────────────────────────────────────────────────────

def main():
    run_jina_flag = "--no-jina" not in sys.argv

    print("Loading strict records...", flush=True)
    records = load_strict()
    print(f"  {len(records)} strict examples loaded.", flush=True)

    print("Building 50/25/25 split...", flush=True)
    split_of = build_split(records)
    split_counts = Counter(split_of[r["repo_name"]] for r in records)
    print(f"  train={split_counts['train']}  val={split_counts['val']}  "
          f"test={split_counts['test']}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "strict_splits.json").write_text(json.dumps({
        "method":  "repository-disjoint greedy 50/25/25 on strict examples",
        "targets": {"train": 0.50, "val": 0.25, "test": 0.25},
        "counts":  dict(split_counts),
        "repo_counts": {s: sum(1 for v in split_of.values() if v == s)
                        for s in ("train", "val", "test")},
        "assignment": dict(sorted(split_of.items())),
    }, indent=2))

    print("Running leakage checks...", flush=True)
    leak = leakage_check(records, split_of)
    (OUT / "leakage_report.json").write_text(json.dumps(leak, indent=2))
    if leak["errors"]:
        print(f"  LEAKAGE ERRORS: {leak['errors']}", flush=True)
    else:
        print("  No leakage detected.", flush=True)

    # ── BM25 ──────────────────────────────────────────────────────────────────
    print("Running BM25...", flush=True)
    t0 = time.time()
    bm25_val, bm25_test, bm25_all = run_bm25(records, split_of)
    bm25_time = round(time.time() - t0, 1)
    bm25_metrics = {
        "val":  compute_metrics(bm25_val),
        "test": compute_metrics(bm25_test),
    }
    (OUT / "results_bm25.json").write_text(
        json.dumps({"metrics": bm25_metrics, "per_example": bm25_all,
                    "runtime_seconds": bm25_time}, indent=2))
    print(f"  BM25 val:  {bm25_metrics['val']}", flush=True)
    print(f"  BM25 test: {bm25_metrics['test']}", flush=True)

    # ── Jina ──────────────────────────────────────────────────────────────────
    jina_metrics = None
    if run_jina_flag:
        print(f"Running Dense Embedding ({DENSE_MODEL})...", flush=True)
        t0 = time.time()
        jina_val, jina_test, jina_all = run_jina(records, split_of)
        jina_time = round(time.time() - t0, 1)
        jina_metrics = {
            "val":  compute_metrics(jina_val),
            "test": compute_metrics(jina_test),
        }
        (OUT / "results_jina.json").write_text(
            json.dumps({"model": DENSE_MODEL,
                        "model_note": (
                            "jinaai/jina-embeddings-v2 and v3 are incompatible with "
                            f"transformers=={__import__('transformers').__version__} "
                            "(removed pytorch_utils helpers and transformers.onnx). "
                            f"{DENSE_MODEL} is used as a comparable pretrained dense "
                            "retrieval baseline."),
                        "metrics": jina_metrics, "per_example": jina_all,
                        "runtime_seconds": jina_time}, indent=2))
        print(f"  Dense val:  {jina_metrics['val']}", flush=True)
        print(f"  Dense test: {jina_metrics['test']}", flush=True)

    # ── Summary ───────────────────────────────────────────────────────────────
    summary = {
        "dataset": "specmine_spec strict (150 examples, path-only retrieval)",
        "split_strategy": "repository-disjoint greedy 50/25/25",
        "split_counts": dict(split_counts),
        "leakage_errors": leak["error_count"],
        "BM25": bm25_metrics,
        "Dense_BGE_small": jina_metrics,
        "dense_model_note": (
            f"jinaai/jina-embeddings-v2/v3 incompatible with transformers "
            f"{__import__('transformers').__version__}; {DENSE_MODEL} used instead"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nDone. Results in evaluation/baselines/", flush=True)


if __name__ == "__main__":
    main()
