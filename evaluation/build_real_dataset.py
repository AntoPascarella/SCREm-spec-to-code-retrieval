"""
build_real_dataset.py - builds a REAL (non-toy) prototype dataset from the
actual SpecMine sample, in the same shape evaluate.py expects.

IMPORTANT - read this before trusting the output:

This is a PROTOTYPE for early development only. It is NOT the official
frozen 70/15/15 train/val/test split described in the team plan - that split
is Student A's deliverable (data lead), and per the team's own workflow rule
("Frozen data after week 2: once Student A publishes the split, nobody
changes it"), everyone should switch to Student A's real split once it
lands. Use this file to start testing BM25/frozen-MiniLM baseline code NOW,
not as the dataset you report results on.

WHY THIS IS ONLY AN APPROXIMATION (a real data gap, not a bug):
SpecMine's repo_trees.parquet only stores metadata (file count, fetch
status) - it does NOT ship the actual list of every file in each repo. So
there is no "ground truth full file tree" available anywhere in this
sample. The candidate_files pool built here is the UNION of file paths that
happen to appear somewhere else in the sample for that repo:
  (a) targets of rel=='code' links from ANY spec in that repo (spec_links)
  (b) file paths marked is_code==1 in that repo's PRs (pr_files)
This is missing every file in the repo that was never referenced by a spec
or touched in a sampled PR - almost certainly a large majority of files in
most repos. Report this limitation if you use this data for real numbers.

TWO LABEL SOURCES (matching the team plan's Labels A / Labels B):
  - correct_files    (Labels A): this spec's own rel=='code' targets from
    spec_links - a direct, explicit spec-to-code reference.
  - labels_b_files    (Labels B): code files (is_code==1) changed in the
    SAME pull request that also changed this exact spec file (is_spec==1),
    matched on (repo_name, file_path) to identify precisely which PRs
    touched THIS spec, not just any spec in the repo. Common lock/config
    files are excluded (see EXCLUDE_PATTERNS below).
  Many specs will have one, the other, both, or neither - that is expected
  and is exactly the RQ2 comparison ("do labels from PR co-changes and
  labels from spec links teach the model the same thing?").

Requires the sibling specmine-official project's data/ folder and
specs.jsonl.gz. Set SCREM_SPECMINE_ROOT to the upstream sample directory.

Run: python3 evaluation/build_real_dataset.py
Output: evaluation/real_data_sample.json
"""
import gzip
import json
import os

import pandas as pd
from tqdm import tqdm

if __package__:
    from .config import SPECMINE_DIR
else:
    from config import SPECMINE_DIR
MIN_POOL_SIZE = 5      # skip repos with a near-useless tiny candidate pool
MAX_POOL_SIZE = 300     # skip repos whose pool is huge outliers (a few reach 2,881)
MAX_EXAMPLES = 100       # keep this prototype small and fast to iterate on

# Common lock/config files to exclude from Labels B, per the team plan's
# "Code files changed in the same PR, minus configs and lock files."
EXCLUDE_PATTERNS = (
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "Cargo.lock",
    "poetry.lock", "Gemfile.lock", "go.sum", "composer.lock",
    ".gitignore", ".gitattributes", "tsconfig.json", "requirements.txt",
)


def is_excluded(file_path):
    name = file_path.rsplit("/", 1)[-1]
    return name in EXCLUDE_PATTERNS or file_path.endswith(".lock")


def main():
    data_dir = os.path.join(SPECMINE_DIR, "data")
    print("Loading SpecMine tables...")
    spec_files = pd.read_parquet(os.path.join(data_dir, "spec_files.parquet"))
    spec_links = pd.read_parquet(os.path.join(data_dir, "spec_links.parquet"))
    pr_files = pd.read_parquet(os.path.join(data_dir, "pr_files.parquet"))

    # --- spec text: specs.jsonl.gz keyed by file_url_sha16 (per SpecMine's README) ---
    print("Loading spec text from specs.jsonl.gz...")
    spec_text_by_id = {}
    with gzip.open(os.path.join(SPECMINE_DIR, "specs.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            spec_text_by_id[rec["file_url_sha16"]] = rec["content"]

    # --- Labels A: rel=='code' links, joined to know which repo/spec they belong to ---
    code_links = spec_links[spec_links.rel == "code"].merge(
        spec_files[["file_url_sha16", "repo_name", "file_path", "spec_tool", "content_fetch_status"]],
        left_on="spec_url_sha16", right_on="file_url_sha16", suffixes=("", "_spec"),
    )
    # Only keep specs whose raw text we actually have.
    code_links = code_links[code_links.content_fetch_status == "done"]

    # --- candidate pool per repo: union of Labels-A targets + is_code PR files ---
    pool_from_links = code_links.groupby("repo_name")["target"].apply(set)
    pr_code_files = pr_files[pr_files.is_code == 1]
    pool_from_prs = pr_code_files.groupby("repo_name")["file_path"].apply(set)

    def candidate_pool(repo_name):
        pool = set()
        if repo_name in pool_from_links.index:
            pool |= pool_from_links[repo_name]
        if repo_name in pool_from_prs.index:
            pool |= pool_from_prs[repo_name]
        return pool

    # --- Labels B lookup: exact (repo_name, file_path) match of a spec to a PR ---
    spec_pr_hits = pr_files[pr_files.is_spec == 1].merge(
        spec_files[["repo_name", "file_path"]].drop_duplicates(),
        on=["repo_name", "file_path"], how="inner",
    )
    # key = (repo_name, spec_file_path) -> set of pr_number values it appeared in
    spec_to_prs = spec_pr_hits.groupby(["repo_name", "file_path"])["pr_number"].apply(set)
    pr_code_by_pr = pr_code_files.groupby(["repo_name", "pr_number"])["file_path"].apply(set)

    def labels_b_for(repo_name, file_path):
        key = (repo_name, file_path)
        if key not in spec_to_prs.index:
            return []
        files = set()
        for pr_number in spec_to_prs[key]:
            pr_key = (repo_name, pr_number)
            if pr_key in pr_code_by_pr.index:
                files |= pr_code_by_pr[pr_key]
        return sorted(f for f in files if not is_excluded(f))

    # --- assemble examples ---
    examples = []
    seen_spec_ids = set()
    bar = tqdm(total=MAX_EXAMPLES, unit="ex", desc="label A", dynamic_ncols=True)
    # group Labels A by spec so each spec becomes ONE example with all its correct files
    for spec_id, group in code_links.groupby("spec_url_sha16"):
        if spec_id in seen_spec_ids:
            continue
        repo_name = group["repo_name"].iloc[0]
        spec_file_path = group["file_path"].iloc[0]
        spec_tool = group["spec_tool"].iloc[0]
        correct_files = sorted(set(group["target"]))

        pool = candidate_pool(repo_name)
        pool_size = len(pool)
        if pool_size < MIN_POOL_SIZE or pool_size > MAX_POOL_SIZE:
            continue  # skip repos with an unusable (too tiny or too huge) pool

        # correct_files must actually be inside the candidate pool, or Recall@K
        # could never reach 1.0 no matter how good a retrieval system is.
        pool |= set(correct_files)

        spec_text = spec_text_by_id.get(spec_id)
        if not spec_text:
            continue

        examples.append({
            "spec_id": spec_id,
            "repo_name": repo_name,
            "spec_tool": spec_tool,
            "spec_text": spec_text,
            "candidate_files": sorted(pool),
            "correct_files": correct_files,
            "labels_b_files": labels_b_for(repo_name, spec_file_path),
        })
        seen_spec_ids.add(spec_id)
        bar.update(1)
        if len(examples) >= MAX_EXAMPLES:
            break
    bar.close()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_data_sample.json")
    with open(out_path, "w") as f:
        json.dump(examples, f, indent=2)

    # --- summary ---
    n_with_labels_b = sum(1 for e in examples if e["labels_b_files"])
    pool_sizes = [len(e["candidate_files"]) for e in examples]
    print(f"\nBuilt {len(examples)} examples -> {out_path}")
    print(f"  distinct repos: {len(set(e['repo_name'] for e in examples))}")
    print(f"  spec_tool breakdown: {pd.Series([e['spec_tool'] for e in examples]).value_counts().to_dict()}")
    print(f"  examples with Labels B also available: {n_with_labels_b}/{len(examples)}")
    print(f"  candidate pool size: min={min(pool_sizes)}, median={sorted(pool_sizes)[len(pool_sizes)//2]}, max={max(pool_sizes)}")


if __name__ == "__main__":
    main()
