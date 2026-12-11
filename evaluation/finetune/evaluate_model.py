"""Evaluate a (pretrained or fine-tuned) Jina model.

Metrics: MRR and Recall@1/5/10 (imported from the baseline script, so they
match evaluation/baselines/summary.json) plus nDCG@10. Each is reported as a
plain average and as a per-repo average.

Usage:
    # pretrained reference; on test_base it should reproduce MRR 0.456
    python evaluation/finetune/evaluate_model.py \
        --splits val test val_base test_base --out runs/pretrained_eval.json

    # a fine-tuned checkpoint, val only (keep test for the very end)
    python evaluation/finetune/evaluate_model.py --model runs/top2/best --splits val
"""

import os

# Reduce GPU memory fragmentation: long-spec attention needs ~3 GB blocks.
# Must be set before torch initialises CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "baselines"))

from data import load_all, correct_indices  # noqa: E402
from run_jina_baseline import compute_metrics, rank_first_correct  # noqa: E402

import math  # noqa: E402

NDCG_K = 10


def ndcg_at_k(scores: list[float], correct: set[int], k: int = NDCG_K) -> float:
    """nDCG@k with binary relevance: rewards ranking ALL correct files high."""
    if not correct:
        return 0.0
    top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    dcg = sum(1 / math.log2(rank + 1) for rank, i in enumerate(top, 1) if i in correct)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(correct), k) + 1))
    return dcg / idcg


def all_metrics(per_example: list[dict]) -> dict:
    """Baseline metrics (MRR, Recall@1/5/10) plus nDCG@10."""
    m = compute_metrics(per_example)
    if per_example:
        m[f"nDCG@{NDCG_K}"] = round(sum(x["ndcg"] for x in per_example) / len(per_example), 4)
    return m

JINA_MODEL = "jinaai/jina-embeddings-v2-base-en"


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def check_versions() -> None:
    """Jina v2's remote code imports transformers.onnx, removed in transformers 5."""
    import transformers
    if int(transformers.__version__.split(".")[0]) >= 5:
        raise SystemExit(
            f"transformers {transformers.__version__} is installed, but Jina v2 needs < 5.\n"
            'Run first: pip install "transformers==4.45.2" "sentence-transformers==3.0.1" rank-bm25')


def load_model(name_or_path: str, device: str | None = None, max_seq_length: int | None = None):
    check_versions()
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(name_or_path, trust_remote_code=True,
                                device=device or pick_device())
    if max_seq_length:
        model.max_seq_length = max_seq_length
    return model


def evaluate_records(model, records: list[dict], doc_batch_size: int = 256) -> list[dict]:
    """Same procedure as run_jina_baseline.run_jina: cosine over path_text."""
    per_example = []
    for r in records:
        q = model.encode(r["spec_text"], normalize_embeddings=True, show_progress_bar=False)
        docs = model.encode([c["path_text"] for c in r["candidate_files"]],
                            batch_size=doc_batch_size, normalize_embeddings=True,
                            show_progress_bar=False)
        scores = (docs @ q).tolist()
        correct = correct_indices(r)
        per_example.append({
            "spec_id": r["spec_id"],
            "repo_name": r["repo_name"],
            "n_candidates": len(r["candidate_files"]),
            "n_correct": len(r["correct_files"]),
            "rank_of_first_correct": rank_first_correct(scores, correct),
            "ndcg": round(ndcg_at_k(scores, correct), 4),
            "spec_timing": r.get("spec_timing"),
        })
    return per_example


def repo_macro(per_example: list[dict]) -> dict:
    """Metrics averaged per repo first, so one big repo can't dominate."""
    by_repo = {}
    for x in per_example:
        by_repo.setdefault(x["repo_name"], []).append(x)
    per_repo = [all_metrics(v) for v in by_repo.values()]
    keys = ["MRR", "Recall@1", "Recall@5", "Recall@10", f"nDCG@{NDCG_K}"]
    return {"n_repos": len(per_repo),
            **{k: round(sum(m[k] for m in per_repo) / len(per_repo), 4) for k in keys}}


def evaluate(model, data: dict, splits=("val",)) -> dict:
    out = {}
    for s in splits:
        per = evaluate_records(model, data[s])
        out[s] = {"metrics": all_metrics(per), "repo_macro": repo_macro(per),
                  "per_example": per}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=JINA_MODEL)
    ap.add_argument("--splits", nargs="+", default=["val"],
                    choices=["train", "val", "test", "val_base", "test_base"],
                    help="val_base/test_base = the baseline's 38/37 examples")
    ap.add_argument("--max-seq-length", type=int, default=8192,
                    help="8192 = same as the baseline; do not change for reported numbers")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    data = load_all()
    model = load_model(args.model, max_seq_length=args.max_seq_length)
    print(f"model={args.model} device={model.device} max_seq_length={model.max_seq_length}",
          flush=True)
    t0 = time.time()
    res = evaluate(model, data, args.splits)
    for s in args.splits:
        print(f"{s:9s} {res[s]['metrics']}", flush=True)
        print(f"{'':9s} per-repo avg {res[s]['repo_macro']}", flush=True)
    print(f"done in {time.time() - t0:.0f}s")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"model": args.model,
                                        "max_seq_length": model.max_seq_length,
                                        "results": res}, indent=2))


if __name__ == "__main__":
    main()
