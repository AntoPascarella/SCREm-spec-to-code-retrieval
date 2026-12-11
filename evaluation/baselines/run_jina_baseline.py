"""Pretrained Jina embedding baseline for spec-to-code path retrieval.

Run with the Jina-compatible venv:
    evaluation/baselines/jina_venv/bin/python3 evaluation/baselines/run_jina_baseline.py

Reads:
    dataset/specmine_spec/strict.jsonl       (150 strict examples, read-only)
    evaluation/baselines/strict_splits.json  (existing 75/38/37 split, never modified)

Writes:
    evaluation/baselines/results_jina_v2_base.json   (per-example ranks + metrics)
    evaluation/baselines/token_length_report.json    (tokenizer stats for spec texts)

Model: jinaai/jina-embeddings-v2-base-en
    - 137M params, 768-dim embeddings
    - 8,192-token maximum input length (vs 512 for standard BERT)
    - No fine-tuning; pretrained weights only
    - Asymmetric retrieval: separate query / document encoding
"""

import json
import re
import sys
import time
import statistics
from pathlib import Path

PROJECT   = Path(__file__).resolve().parent.parent.parent
# Respect SCREM_DATASET_ROOT env var so teammates can point to their UB Box download.
import os as _os
_dataset_root = Path(_os.environ.get("SCREM_DATASET_ROOT", PROJECT / "dataset"))
STRICT    = _dataset_root / "specmine_spec" / "strict.jsonl"
SPLITS    = Path(__file__).parent / "strict_splits.json"
OUT       = Path(__file__).parent

JINA_MODEL = "jinaai/jina-embeddings-v2-base-en"


# ── helpers ────────────────────────────────────────────────────────────────────

def load_strict():
    records = []
    with open(STRICT) as fh:
        for line in fh:
            records.append(json.loads(line))
    return records


def load_split_of():
    return json.loads(SPLITS.read_text())["assignment"]


def rank_first_correct(scores: list, correct_idx: set) -> int | None:
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    for rank, idx in enumerate(order, 1):
        if idx in correct_idx:
            return rank
    return None


def compute_metrics(results: list) -> dict:
    """
    MRR  = mean(1 / rank_of_first_correct_file)
    R@K  = fraction of examples where ≥1 correct file is in top-K
           (binary per example; does NOT require ALL correct files in top-K)
    """
    n = len(results)
    if n == 0:
        return {}
    mrr = sum((1.0 / x["rank_of_first_correct"]) if x["rank_of_first_correct"] else 0.0
              for x in results) / n
    def recall_at(k):
        return sum(1 for x in results
                   if x["rank_of_first_correct"] and x["rank_of_first_correct"] <= k) / n
    return {
        "n":          n,
        "MRR":        round(mrr, 4),
        "Recall@1":   round(recall_at(1), 4),
        "Recall@5":   round(recall_at(5), 4),
        "Recall@10":  round(recall_at(10), 4),
    }


# ── token-length analysis ──────────────────────────────────────────────────────

def token_length_report(records, tokenizer, max_tokens: int) -> dict:
    """Tokenize all spec texts and all path_texts; report truncation stats."""
    spec_lens, path_lens = [], []
    truncated_specs = 0

    for r in records:
        ids = tokenizer.encode(r["spec_text"], add_special_tokens=True)
        n   = len(ids)
        spec_lens.append(n)
        if n > max_tokens:
            truncated_specs += 1

        for c in r["candidate_files"]:
            path_ids = tokenizer.encode(c["path_text"], add_special_tokens=True)
            path_lens.append(len(path_ids))

    spec_lens_s = sorted(spec_lens)
    path_lens_s = sorted(path_lens)
    n_spec = len(spec_lens)

    def pct(lst_sorted, threshold):
        return round(100 * sum(1 for x in lst_sorted if x > threshold) / len(lst_sorted), 1)

    return {
        "jina_max_tokens": max_tokens,
        "spec_texts": {
            "n":                   n_spec,
            "mean":                round(statistics.mean(spec_lens), 1),
            "median":              statistics.median(spec_lens),
            "p95":                 spec_lens_s[int(0.95 * n_spec)],
            "max":                 max(spec_lens),
            "pct_over_512":        pct(spec_lens_s, 512),
            "pct_over_jina_max":   pct(spec_lens_s, max_tokens),
            "n_truncated_by_jina": truncated_specs,
        },
        "candidate_path_texts": {
            "n":      len(path_lens),
            "mean":   round(statistics.mean(path_lens), 1),
            "median": statistics.median(path_lens),
            "max":    max(path_lens),
            "pct_over_512":       pct(path_lens_s, 512),
            "pct_over_jina_max":  pct(path_lens_s, max_tokens),
        },
        "note": (
            "path_text is the pre-tokenised path string from the pipeline "
            "(e.g. 'src components auth login handler ts'). "
            "These are always very short; truncation is not a concern for documents."
        ),
    }


# ── Jina inference ─────────────────────────────────────────────────────────────

def run_jina(records, split_of, model, max_tokens):
    import numpy as np

    per_example = []

    for n, r in enumerate(records, 1):
        if n % 15 == 0:
            print(f"  [{n}/{len(records)}]", flush=True)

        # Jina v2 uses a simple mean-pooling approach;
        # no special query/document prefix required (unlike BGE).
        # Encode spec text as query; truncation applied by the model.
        query_emb = model.encode(
            r["spec_text"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        doc_texts = [c["path_text"] for c in r["candidate_files"]]
        doc_embs  = model.encode(
            doc_texts,
            batch_size=256,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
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


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    import transformers as tf_module
    print(f"transformers: {tf_module.__version__}", flush=True)

    from sentence_transformers import SentenceTransformer

    print(f"Loading {JINA_MODEL} ...", flush=True)
    model = SentenceTransformer(JINA_MODEL, trust_remote_code=True)
    tokenizer = model.tokenizer
    max_tokens = model.max_seq_length        # 8192 for Jina v2-base
    dim = model.get_sentence_embedding_dimension()
    print(f"  dim={dim}, max_seq_length={max_tokens}", flush=True)

    records  = load_strict()
    split_of = load_split_of()
    print(f"  {len(records)} strict examples loaded.", flush=True)

    # ── Token-length analysis ─────────────────────────────────────────────────
    print("Analysing token lengths...", flush=True)
    tok_report = token_length_report(records, tokenizer, max_tokens)
    (OUT / "token_length_report.json").write_text(
        json.dumps(tok_report, indent=2))
    s = tok_report["spec_texts"]
    print(f"  spec tokens: median={s['median']} p95={s['p95']} max={s['max']} "
          f"  >512={s['pct_over_512']}%  >Jina-max={s['pct_over_jina_max']}%", flush=True)

    # ── Jina inference ────────────────────────────────────────────────────────
    print("Running Jina inference...", flush=True)
    t0 = time.time()
    val_res, test_res, per_example = run_jina(records, split_of, model, max_tokens)
    elapsed = round(time.time() - t0, 1)

    metrics = {
        "val":  compute_metrics(val_res),
        "test": compute_metrics(test_res),
    }
    print(f"  val:  {metrics['val']}", flush=True)
    print(f"  test: {metrics['test']}", flush=True)

    (OUT / "results_jina_v2_base.json").write_text(json.dumps({
        "model":            JINA_MODEL,
        "model_params":     "137M",
        "embedding_dim":    dim,
        "max_seq_length":   max_tokens,
        "transformers_ver": tf_module.__version__,
        "note": (
            "Pretrained only — no fine-tuning. "
            "Run in isolated venv (transformers==4.45.2) separate from the main "
            "project environment (transformers==5.19.0)."
        ),
        "metrics":          metrics,
        "per_example":      per_example,
        "runtime_seconds":  elapsed,
    }, indent=2))
    print(f"Done in {elapsed}s. Saved to results_jina_v2_base.json", flush=True)


if __name__ == "__main__":
    main()
