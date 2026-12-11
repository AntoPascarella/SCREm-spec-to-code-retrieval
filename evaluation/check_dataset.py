"""Validate an exported path-only dataset before any model sees it.

Integrity (all must pass):
  - required fields present; spec_text non-empty
  - spec_text byte-identical to the git version named in spec_text_source
  - path_text recomputes from path (BM25 and Jina get the same document)
  - candidate paths unique; labels subset of candidates; status modified/deleted
  - fingerprint recomputes; no PR twice; strict and relaxed disjoint
  - every repository belongs to exactly one split
  - code store: every candidate's blob exists and hashes back to its git sha

Report, using the jinaai/jina-embeddings-v2-small-en tokenizer (8192 tokens):
  - spec_text and path_text token lengths
  - candidate pool size and random-ranking baselines
  - path-only diagnostics: duplicate file names, specs that name a label file
  - with --with-code: source-code token lengths (for a later experiment)

Usage: python evaluation/check_dataset.py dataset/pilot [--with-code]
"""

import hashlib
import json
import re
import sqlite3
import statistics
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from specmine_pipeline import CACHE_DIR, fingerprint, path_document

JINA = "jinaai/jina-embeddings-v2-small-en"
MAX_TOKENS = 8192
REQUIRED = ["spec_id", "repo_name", "spec_text", "spec_path", "pr_number",
            "pre_change_commit", "candidate_files", "correct_files", "split"]


def git_blob_sha(text: str) -> str:
    data = text.encode("utf-8")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def dist(xs, limit=MAX_TOKENS):
    xs = sorted(xs)
    if not xs:
        return {}
    return {"n": len(xs), "median": round(statistics.median(xs), 1),
            "p95": xs[min(len(xs) - 1, int(0.95 * len(xs)))], "max": xs[-1],
            f"pct_over_{limit}": round(100 * sum(x > limit for x in xs) / len(xs), 1)}


def mean(xs):
    return round(statistics.mean(xs), 3) if xs else None


def check(data_dir: Path, with_code: bool = False) -> dict:
    groups = {g: [json.loads(l) for l in open(data_dir / f"{g}.jsonl")] for g in ("strict", "relaxed")}
    conn = sqlite3.connect(data_dir / "code_store" / "blobs.sqlite")
    stored = {row[0] for row in conn.execute("SELECT blob_sha FROM blobs")}

    errors, seen_pr, repo_split = [], {}, {}
    for g, rows in groups.items():
        for r in rows:
            tag = f"{g}:{r['repo_name']}#{r['pr_number']}"
            errors += [f"{tag} missing {k}" for k in REQUIRED if r.get(k) in (None, "", [])]
            key = (r["repo_name"], r["pr_number"])
            if key in seen_pr:
                errors.append(f"{tag} PR already in {seen_pr[key]}")
            seen_pr[key] = g
            if repo_split.setdefault(r["repo_name"], r["split"]) != r["split"]:
                errors.append(f"{tag} repo in two splits")
            commit, path = r["spec_text_source"].split(":", 1)
            hist = CACHE_DIR / f"{r['repo_name'].replace('/', '__')}.history"
            git_text = subprocess.run(["git", f"--git-dir={hist}", "show", f"{commit}:{path}"],
                                      capture_output=True).stdout.decode("utf-8", "replace")
            if git_text != r["spec_text"]:
                errors.append(f"{tag} spec_text differs from {r['spec_text_source']}")
            paths = [c["path"] for c in r["candidate_files"]]
            if len(paths) != len(set(paths)):
                errors.append(f"{tag} duplicate candidate paths")
            if any(c["path_text"] != path_document(c["path"]) for c in r["candidate_files"]):
                errors.append(f"{tag} path_text does not recompute")
            n_missing = sum(c["blob_sha"] not in stored for c in r["candidate_files"])
            if n_missing:
                errors.append(f"{tag} {n_missing} candidates missing from code store")
            for lab in r["correct_files"]:
                if lab["path"] not in set(paths):
                    errors.append(f"{tag} label {lab['path']} not a candidate")
                if lab["status"] not in ("modified", "deleted"):
                    errors.append(f"{tag} label {lab['path']} status {lab['status']}")
            if fingerprint(r["candidate_files"], r["correct_files"]) != r["fingerprint"]:
                errors.append(f"{tag} fingerprint mismatch")
    lossy = sum(git_blob_sha(t) != s for s, t in conn.execute("SELECT blob_sha, content FROM blobs"))

    tok = Tokenizer.from_file(hf_hub_download(JINA, "tokenizer.json"))
    tok.no_truncation()
    report = {}
    for g, rows in groups.items():
        n_cands = [len(r["candidate_files"]) for r in rows]
        n_labels = [len(r["correct_files"]) for r in rows]
        ambiguous, named_path, named_file, rand_r10, rand_mrr = 0, 0, 0, [], []
        n_label_total = 0
        for r in rows:
            names = [c["path"].rsplit("/", 1)[-1] for c in r["candidate_files"]]
            spec = r["spec_text"].lower()
            n = len(r["candidate_files"])
            for lab in r["correct_files"]:
                n_label_total += 1
                base = lab["path"].rsplit("/", 1)[-1]
                ambiguous += names.count(base) > 1
                named_path += lab["path"].lower() in spec
                named_file += re.search(rf"(?<![\w.-]){re.escape(base.lower())}(?![\w-])", spec) is not None
            # Random ranking: expected recall@10, and expected reciprocal rank of
            # the best label (k labels among n: E[1/rank_min] = sum_j P(min=j)/j).
            k = len(r["correct_files"])
            rand_r10.append(min(1.0, 10 / n))
            p_ge = lambda j: 1.0 if j == 1 else statistics.math.comb(n - j + 1, k) / statistics.math.comb(n, k)
            rand_mrr.append(sum((p_ge(j) - p_ge(j + 1)) / j for j in range(1, n - k + 2)))
        report[g] = {
            "examples": len(rows),
            "repos": len({r["repo_name"] for r in rows}),
            "splits": {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")},
            "spec_tokens": dist([len(tok.encode(r["spec_text"]).ids) for r in rows]),
            "path_text_tokens": dist([len(e.ids) for e in tok.encode_batch(
                [c["path_text"] for r in rows for c in r["candidate_files"]])]),
            "candidates_per_example": dist(n_cands, limit=1000),
            "labels_per_example": dist(n_labels, limit=10),
            "label_test_file_pct": round(100 * sum(l["is_test"] for r in rows for l in r["correct_files"])
                                         / max(1, n_label_total), 1),
            "path_only_diagnostics": {
                "label_filename_not_unique_pct": round(100 * ambiguous / max(1, n_label_total), 1),
                "label_full_path_in_spec_pct": round(100 * named_path / max(1, n_label_total), 1),
                "label_filename_in_spec_pct": round(100 * named_file / max(1, n_label_total), 1),
                "random_recall_at_10": mean(rand_r10),
                "random_mrr": mean(rand_mrr),
            },
        }
        if with_code:
            contents = {s: t for s, t in conn.execute("SELECT blob_sha, content FROM blobs")}
            shas = sorted({c["blob_sha"] for r in rows for c in r["candidate_files"]})
            report[g]["code_tokens_unique_files"] = dist(
                [len(e.ids) for e in tok.encode_batch([contents[s] for s in shas])])
    return {"errors": errors, "code_store_lossy_blobs": lossy, "code_store_blobs": len(stored),
            "split_by_repo": {s: sorted(r for r, x in repo_split.items() if x == s)
                              for s in ("train", "val", "test")},
            "report": report}


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), "--with-code" in sys.argv), indent=2))
