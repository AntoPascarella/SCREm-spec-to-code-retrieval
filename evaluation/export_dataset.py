"""Write built records into the path-only retrieval dataset.

    <out_dir>/
      strict.jsonl       spec text verified to exist before the first code change
      relaxed.jsonl      spec first appears alongside the implementation
      rejected.jsonl     ids + failed checks only (for the filtering report)
      code_store/blobs.sqlite
                         blob_sha -> exact source text (NOT used by the
                         path-only experiment; kept for a later one)

Path-only experiment:
  query    = spec_text (full historical specification)
  document = candidate_files[i].path_text  (normalised path, identical for
             BM25 and Jina; candidate_files[i].path is the id)
  labels   = correct_files[*].path (existing files modified or deleted)

Each candidate also keeps its blob_sha, so source code can be joined from the
code store later without rebuilding. `fingerprint` (paths + blob shas +
labels) must match between models' result files.
"""

import json
from pathlib import Path

EXAMPLE_FIELDS = [
    "spec_id", "repo_name", "split", "spec_tool", "spec_path", "spec_pre_change_path",
    "spec_text", "spec_text_source", "spec_timing", "other_spec_ids_in_pr",
    "pr_number", "pr_title", "pre_change_commit", "pr_head_commit",
    "candidate_files", "correct_files", "fingerprint", "manual_review",
]


def export(records, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = {"strict": [], "relaxed": [], "rejected": []}
    for r in records:
        if r["classification"] == "rejected":
            groups["rejected"].append({
                **{k: r.get(k) for k in ("spec_id", "repo_name", "pr_number", "pr_title", "stratum", "source",
                                         "spec_timing", "pre_change_commit", "pr_head_commit", "failed_checks")},
                "issues": r.get("issues", []),
                "link_evidence": r.get("checks", {}).get("link_evidence"),
                "pre_change_commit_check": r.get("checks", {}).get("pre_change_commit")})
        else:
            groups[r["classification"]].append({**{k: r[k] for k in EXAMPLE_FIELDS},
                                                 "stratum": r.get("stratum"), "source": r.get("source")})
    for name, rows in groups.items():
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in sorted(rows, key=lambda x: (x["repo_name"], x["pr_number"])):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {k: len(v) for k, v in groups.items()} | {
        "candidate_paths": sum(len(r["candidate_files"]) for g in ("strict", "relaxed") for r in groups[g])}
    print("exported:", summary)
    return summary
