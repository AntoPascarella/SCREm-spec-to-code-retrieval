"""PILOT DIAGNOSTICS -- path-only retrieval baselines (no training).

Query    : spec_text (full historical specification)
Documents: candidate_files[*].path_text (normalised file path; NO source code)
Labels   : correct_files[*].path (existing files modified or deleted by the PR)

Both systems rank exactly the same candidate list of every example against the
same labels (the example's `fingerprint` is recorded with each result).

  BM25 : Okapi BM25 (k1=1.2, b=0.75), statistics computed inside each
         example's own candidate set. Query and documents use the same
         tokenisation as path_text (lower-case, split on camelCase and
         non-alphanumerics).
  Jina : pretrained jinaai/jina-embeddings-v2-small-en, mean pooling,
         cosine similarity, max_seq_length 8192. Spec texts longer than
         8192 tokens are truncated by the model (reported, not hidden).

Ties are broken by path (alphabetical), so rankings are deterministic.
Metrics: MRR and Recall@1/5/10 from evaluate.py (Recall@K = fraction of an
example's correct files found in its top K, averaged over examples).

Usage: python evaluation/run_path_baselines.py [dataset/pilot] [strict|relaxed]
"""

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import recall_at_k, reciprocal_rank
from specmine_pipeline import PROJECT, path_document

JINA = "jinaai/jina-embeddings-v2-small-en"
JINA_REVISION = "44e7d1d6caec8c883c2d4b207588504d519788d0"  # pinned model snapshot
KS = (1, 5, 10)
BOOTSTRAP_SEED = 13


def tokenize(text: str):
    return path_document(text).split()


def bm25_scores(query, docs, k1=1.2, b=0.75):
    """Okapi BM25 of one query against the documents of ONE candidate set."""
    doc_tokens = [tokenize(d) for d in docs]
    n = len(doc_tokens)
    avgdl = sum(map(len, doc_tokens)) / n
    df = Counter(t for toks in doc_tokens for t in set(toks))
    idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    q = Counter(tokenize(query))
    scores = []
    for toks in doc_tokens:
        tf = Counter(toks)
        s = 0.0
        for t, qf in q.items():
            if t in tf:
                s += qf * idf[t] * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(toks) / avgdl))
        scores.append(s)
    return scores


def rank(paths, scores):
    return [p for _, p in sorted(zip(scores, paths), key=lambda x: (-x[0], x[1]))]


def metrics(ranked, correct):
    out = {"RR": reciprocal_rank(ranked, correct)}
    for k in KS:
        out[f"R@{k}"] = recall_at_k(ranked, correct, k)
    return out


def random_expectation(n, n_correct):
    """Expected metrics of a uniformly random ranking (n candidates)."""
    out = {f"R@{k}": min(1.0, k / n) for k in KS}
    p_ge = lambda j: math.comb(n - j + 1, n_correct) / math.comb(n, n_correct)
    out["RR"] = sum((p_ge(j) - p_ge(j + 1)) / j for j in range(1, n - n_correct + 2))
    return out


def summarise(per_example, key):
    vals = [e[key] for e in per_example]
    mean = sum(vals) / len(vals)
    rng = random.Random(BOOTSTRAP_SEED)
    boots = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(2000))
    return {"mean": round(mean, 4), "ci95": (round(boots[50], 4), round(boots[1949], 4))}


def main():
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "dataset" / "pilot"
    group = sys.argv[2] if len(sys.argv) > 2 else "strict"
    rows = [json.loads(l) for l in open(data_dir / f"{group}.jsonl")]

    from sentence_transformers import SentenceTransformer
    import sentence_transformers
    import torch
    import transformers
    model = SentenceTransformer(JINA, revision=JINA_REVISION, trust_remote_code=True, device="cpu")
    model.max_seq_length = 8192
    tok = model.tokenizer

    # ---- embed every unique candidate path_text once ----
    unique_docs = sorted({c["path_text"] for r in rows for c in r["candidate_files"]})
    doc_emb = model.encode(unique_docs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    doc_index = {d: i for i, d in enumerate(unique_docs)}
    n_candidates = sum(len(r["candidate_files"]) for r in rows)
    embedding_check = {
        "candidate_refs": n_candidates,
        "unique_path_texts": len(unique_docs),
        "embeddings": int(doc_emb.shape[0]),
        "all_candidates_embedded": all(c["path_text"] in doc_index for r in rows for c in r["candidate_files"]),
        "finite": bool(np.isfinite(doc_emb).all()),
        "max_path_text_tokens": max(len(tok(d)["input_ids"]) for d in unique_docs),
    }

    # ---- queries ----
    spec_tokens = [len(tok(r["spec_text"])["input_ids"]) for r in rows]  # incl. [CLS]/[SEP]
    q_emb = []
    for r in rows:  # one at a time: specs have very different lengths
        q_emb.append(model.encode([r["spec_text"]], normalize_embeddings=True, show_progress_bar=False)[0])
    truncation = {"limit_tokens": model.max_seq_length,
                  "spec_tokens_median": int(np.median(spec_tokens)), "spec_tokens_max": max(spec_tokens),
                  "specs_truncated": sum(t > model.max_seq_length for t in spec_tokens),
                  "truncated_examples": [f"{r['repo_name']}#{r['pr_number']}" for r, t in
                                         zip(rows, spec_tokens) if t > model.max_seq_length]}

    per_example, rankings = [], {}
    for r, q in zip(rows, q_emb):
        paths = [c["path"] for c in r["candidate_files"]]
        texts = [c["path_text"] for c in r["candidate_files"]]
        correct = [c["path"] for c in r["correct_files"]]
        bm25 = bm25_scores(r["spec_text"], texts)
        jina = (doc_emb[[doc_index[t] for t in texts]] @ q).tolist()
        ranked = {"bm25": rank(paths, bm25), "jina": rank(paths, jina)}
        score_of = {"bm25": dict(zip(paths, bm25)), "jina": dict(zip(paths, jina))}
        key = f"{r['repo_name']}#{r['pr_number']}"
        rankings[key] = {m: [(p, round(score_of[m][p], 4)) for p in ranked[m][:10]] for m in ranked}
        per_example.append({
            "example": key, "fingerprint": r["fingerprint"], "split": r["split"],
            "n_candidates": len(paths), "n_correct": len(correct),
            "bm25_correct_with_zero_score": sum(score_of["bm25"][p] == 0 for p in correct),
            "bm25": metrics(ranked["bm25"], correct), "jina": metrics(ranked["jina"], correct),
            "random": random_expectation(len(paths), len(correct)),
        })

    summary = {}
    for system in ("bm25", "jina", "random"):
        flat = [e[system] for e in per_example]
        summary[system] = {m: summarise(flat, m) for m in ["RR", "R@1", "R@5", "R@10"]}
    out = {
        "label": "PILOT DIAGNOSTICS - not a final evaluation (small sample, no repo-disjoint test split)",
        "dataset": str(data_dir), "group": group, "examples": len(rows),
        "versions": {"model": JINA, "model_revision": JINA_REVISION, "torch": torch.__version__,
                     "transformers": transformers.__version__,
                     "sentence_transformers": sentence_transformers.__version__},
        "embedding_check": embedding_check, "spec_truncation": truncation,
        "summary (mean, bootstrap 95% CI over examples)": summary,
        "per_example": per_example, "top10": rankings,
    }
    results = PROJECT / "results" / f"pilot_path_baselines_{group}.json"
    results.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print(out["label"])
    print(f"{group}: {len(rows)} examples | embedding check {embedding_check} | truncation {truncation}")
    print(f"{'system':<8}" + "".join(f"{m:>22}" for m in ["MRR", "Recall@1", "Recall@5", "Recall@10"]))
    for system, s in summary.items():
        print(f"{system:<8}" + "".join(f"{s[m]['mean']:>8.3f} [{s[m]['ci95'][0]:.2f},{s[m]['ci95'][1]:.2f}]"
                                      for m in ["RR", "R@1", "R@5", "R@10"]))
    print(f"wrote {results}")


if __name__ == "__main__":
    main()
