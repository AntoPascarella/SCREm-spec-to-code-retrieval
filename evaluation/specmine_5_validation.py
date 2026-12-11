"""Minimal validation pipeline for 5 real SpecMine examples.

This script follows the dataset schema exactly as shipped by the official
SpecMine sample and builds a conservative prototype dataset for the retrieval
problem without pretending the repository snapshot is fully available.

Important: it does NOT reconstruct the full pre-change file tree. The sample
ships raw spec Markdown plus PR / file metadata, but not the full repo snapshot
before implementation. For a reliable final dataset, each candidate repo must be
fetched at the commit before the implementation PR and filtered there.
"""

import gzip
import json
from pathlib import Path

import pandas as pd

if __package__:
    from .config import SPECMINE_DIR
else:
    from config import SPECMINE_DIR
OUT_PATH = Path(__file__).with_name("specmine_5_validation.json")

DOC_EXCLUDE_SEGMENTS = (
    "docs/",
    "documentation/",
    "website/",
    "examples/",
    "example/",
    "public/",
    "assets/",
    "generated/",
    "vendor/",
    "dist/",
    "build/",
    "coverage/",
    "node_modules/",
    ".github/",
)
DOC_EXCLUDE_NAMES = {
    "readme.md",
    "readme.rst",
    "readme.txt",
    "changelog.md",
    "changelog.rst",
    "license",
    "license.md",
    "license.txt",
    "contributing.md",
    "contributing.rst",
    "requirements.txt",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "cargo.lock",
    "go.sum",
    "composer.lock",
    "gemfile.lock",
    ".gitignore",
    ".gitattributes",
    "tsconfig.json",
}


def is_eligible_code_path(file_path: str) -> bool:
    """Very conservative code-file filter for prototype labels."""
    path = file_path.lower()
    if not path or path.startswith("/"):
        return False
    name = path.rsplit("/", 1)[-1]
    if name in DOC_EXCLUDE_NAMES:
        return False
    if any(seg in path for seg in DOC_EXCLUDE_SEGMENTS):
        return False
    if path.endswith((
        ".md", ".rst", ".txt", ".json", ".yaml", ".yml",
        ".toml", ".ini", ".cfg", ".lock", ".svg", ".png",
        ".jpg", ".jpeg", ".gif", ".webp", ".css", ".scss",
        ".less", ".map", ".csv",
    )):
        return False
    return True


def load_spec_text():
    spec_text = {}
    with gzip.open(SPECMINE_DIR / "specs.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            spec_text[rec["file_url_sha16"]] = rec["content"]
    return spec_text


def main():
    print("Loading SpecMine parquet tables...")
    spec_files = pd.read_parquet(SPECMINE_DIR / "data" / "spec_files.parquet")
    pr_files = pd.read_parquet(SPECMINE_DIR / "data" / "pr_files.parquet")
    pull_requests = pd.read_parquet(SPECMINE_DIR / "data" / "pull_requests.parquet")

    # Exact key checks from the official schema.
    # spec_files: file_url_sha16 -> spec content record in specs.jsonl.gz
    # pr_files: (repo_name, pr_number, file_path) identifies the file change in a PR
    # pull_requests: (repo_name, pr_number) identifies the PR metadata
    # spec_links is not used here because we are validating explicit spec-to-PR co-change
    # ground truth; the spec-to-code reference layer is separate and much noisier.

    spec_rows = spec_files[["file_url_sha16", "repo_name", "file_path", "content_fetch_status", "not_spec_filter", "spec_tool"]].drop_duplicates()

    # Step 1: kept-spec files only with content fetched.
    usable_specs = spec_rows[(spec_rows["content_fetch_status"] == "done") & (spec_rows["not_spec_filter"] == 0)]
    print(f"[1] usable spec rows after content-fetch + kept-spec filter: {len(usable_specs)}")

    # Step 2: exact match between spec file path and a spec-touching PR.
    spec_pr_hits = pr_files[pr_files["is_spec"] == 1].merge(
        usable_specs[["repo_name", "file_path", "file_url_sha16", "spec_tool"]],
        on=["repo_name", "file_path"],
        how="inner",
    )
    spec_pr_hits = spec_pr_hits.merge(
        pull_requests[["repo_name", "pr_number", "is_merged", "state", "title"]],
        on=["repo_name", "pr_number"],
        how="inner",
    )
    spec_pr_hits = spec_pr_hits[(spec_pr_hits["is_merged"] == 1)]
    print(f"[2] spec-touching merged PR rows: {len(spec_pr_hits)}")

    # Step 3: eligible code-file labels = existing files modified/removed in PR.
    eligible_code = pr_files[
        (pr_files["is_code"] == 1)
        & (pr_files["change_status"].isin(["modified", "removed"]))
        & (pr_files["file_path"].map(is_eligible_code_path))
    ].copy()
    print(f"[3] existing code file changes in PRs after filtering by status and path: {len(eligible_code)}")

    # Step 4: keep only PRs with at least one eligible existing code file label.
    spec_pr_valid = spec_pr_hits[["repo_name", "pr_number", "file_url_sha16", "spec_tool", "title"]].drop_duplicates()
    valid_examples = []
    for spec_id, group in spec_pr_valid.groupby("file_url_sha16"):
        repo_name = group["repo_name"].iloc[0]
        pr_numbers = group["pr_number"].unique()
        valid_labels = set()
        for pr_number in pr_numbers:
            files = eligible_code[(eligible_code["repo_name"] == repo_name) & (eligible_code["pr_number"] == pr_number)]["file_path"]
            valid_labels |= set(files)
        if valid_labels:
            valid_examples.append({
                "spec_id": spec_id,
                "repo_name": repo_name,
                "spec_tool": group["spec_tool"].iloc[0],
                "pr_numbers": sorted(pr_numbers.tolist()),
                "correct_files": sorted(valid_labels),
            })
    print(f"[4] spec IDs with at least one eligible existing code-file label: {len(valid_examples)}")

    # Step 5: require actual spec text in raw content archive.
    spec_text_by_id = load_spec_text()
    usable = []
    rejected = []
    for ex in valid_examples:
        text = spec_text_by_id.get(ex["spec_id"])
        if not text:
            rejected.append((ex["spec_id"], "missing spec text"))
            continue
        usable.append({
            **ex,
            "spec_text": text,
        })
    print(f"[5] after checking raw spec text availability: {len(usable)}")

    # Candidate pool: approximate only; use the PR-layer code paths for each repo.
    # This intentionally excludes full repo reconstruction and is therefore a prototype.
    candidate_pool_by_repo = {}
    for repo_name, g in pr_files[(pr_files["is_code"] == 1) & (pr_files["file_path"].map(is_eligible_code_path))].groupby("repo_name"):
        candidate_pool_by_repo[repo_name] = sorted(set(g["file_path"]))

    # Build 5 validation examples.
    records = []
    for ex in usable[:5]:
        repo_name = ex["repo_name"]
        pool = candidate_pool_by_repo.get(repo_name, [])
        pr_number = ex["pr_numbers"][0]
        records.append({
            "spec_id": ex["spec_id"],
            "repo_name": repo_name,
            "spec_tool": ex["spec_tool"],
            "spec_path": spec_files[(spec_files["file_url_sha16"] == ex["spec_id"]) & (spec_files["repo_name"] == repo_name)]["file_path"].iloc[0],
            "spec_text": ex["spec_text"],
            "pr_number": pr_number,
            "pr_title": pull_requests[(pull_requests["repo_name"] == repo_name) & (pull_requests["pr_number"] == pr_number)]["title"].iloc[0],
            "pre_change_commit": None,
            "candidate_files": [
                {"path": p, "content": None} for p in pool[:50]
            ],
            "correct_files": [
                {"path": p, "status": "modified_or_removed", "content": None}
                for p in sorted(ex["correct_files"])
            ],
            "notes": [
                "This is a prototype record: candidate pool is only the approximate repo-level PR/code union, not the full repo snapshot before the implementation PR.",
                "The shipped SpecMine sample does not include the pre-change repository tree or actual file contents for the full candidate set.",
            ],
        })

    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"\nWrote {len(records)} validation records to {OUT_PATH}")
    print("Sample records:")
    for rec in records:
        print(json.dumps({
            "spec_id": rec["spec_id"],
            "repo_name": rec["repo_name"],
            "spec_path": rec["spec_path"],
            "pr_number": rec["pr_number"],
            "correct_files": [x["path"] for x in rec["correct_files"][:10]],
            "candidate_files_count": len(rec["candidate_files"]),
            "pre_change_commit": rec["pre_change_commit"],
        }, ensure_ascii=False))

    print("\nFirst spec text preview:")
    print(records[0]["spec_text"][:400].replace("\n", " "))

if __name__ == "__main__":
    main()
