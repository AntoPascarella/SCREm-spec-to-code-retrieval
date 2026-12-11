"""
build_real_dataset_labelB.py - same idea as build_real_dataset.py, but uses
ONLY Label B (PR co-change) as the ground truth, per the team's decision to
start with Label B for now. Label A is not used as correct_files here at
all (kept as a reference field only, for later comparison).

WHY A SIZE FILTER ON PRs (the fix for the noise we found in Label B):
Some spec-touching PRs change 1,000+ files in one commit (e.g. a dependency
bump) - every one of those files would otherwise get labeled "correct" for
whatever spec that PR also touched, which is not real signal. Checked the
actual distribution of n_code_files across the 4,294 spec-touching,
code-touching PRs in the sample:
    median = 11 files, 75th percentile = 24 files, max = 2,853 files
MAX_PR_CODE_FILES = 50 keeps 89.3% of PRs (3,836 of 4,294) and only drops
the genuine outliers - not a guess, this is checked against the real
distribution above.

Still inherits the same candidate-pool limitation as build_real_dataset.py:
SpecMine does not ship each repo's full file tree, so candidate_files is an
approximation (see that file's docstring for the full explanation). This is
STILL a prototype, not Student A's frozen split - swap to that once it
lands.

Run: python3 evaluation/build_real_dataset_labelB.py
Output: evaluation/real_data_sample_labelB.json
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
MIN_POOL_SIZE = 5
MAX_POOL_SIZE = 300
MAX_EXAMPLES = 100
MAX_PR_CODE_FILES = 50  # drop PRs bigger than this - see docstring above for why 50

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
    pull_requests = pd.read_parquet(os.path.join(data_dir, "pull_requests.parquet"))

    print("Loading spec text from specs.jsonl.gz...")
    spec_text_by_id = {}
    with gzip.open(os.path.join(SPECMINE_DIR, "specs.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            spec_text_by_id[rec["file_url_sha16"]] = rec["content"]

    # --- THE NOISE FILTER: drop PRs bigger than MAX_PR_CODE_FILES before using them for anything ---
    clean_prs = pull_requests[pull_requests.n_code_files <= MAX_PR_CODE_FILES]
    print(f"Kept {len(clean_prs)}/{len(pull_requests)} PRs after the <= {MAX_PR_CODE_FILES}-code-file filter.")

    # Inner merge on (repo_name, pr_number) - much faster than a row-by-row .apply
    # over all 288k pr_files rows, and does exactly the same filtering.
    pr_files_clean = pr_files.merge(
        clean_prs[["repo_name", "pr_number"]].drop_duplicates(), on=["repo_name", "pr_number"], how="inner",
    )

    # --- candidate pool per repo: union of Labels-A targets (any spec) + is_code PR files (clean PRs only) ---
    code_links_all = spec_links[spec_links.rel == "code"].merge(
        spec_files[["file_url_sha16", "repo_name"]], left_on="spec_url_sha16", right_on="file_url_sha16",
    )
    pool_from_links = code_links_all.groupby("repo_name")["target"].apply(set)
    pr_code_files = pr_files_clean[pr_files_clean.is_code == 1]
    pool_from_prs = pr_code_files.groupby("repo_name")["file_path"].apply(set)

    def candidate_pool(repo_name):
        pool = set()
        if repo_name in pool_from_links.index:
            pool |= pool_from_links[repo_name]
        if repo_name in pool_from_prs.index:
            pool |= pool_from_prs[repo_name]
        return pool

    # --- Label B: exact (repo_name, file_path) match of a spec to a (clean) PR ---
    spec_pr_hits = pr_files_clean[pr_files_clean.is_spec == 1].merge(
        spec_files[["repo_name", "file_path", "file_url_sha16", "spec_tool", "content_fetch_status"]].drop_duplicates(),
        on=["repo_name", "file_path"], how="inner",
    )
    spec_pr_hits = spec_pr_hits[spec_pr_hits.content_fetch_status == "done"]

    pr_code_by_pr = pr_code_files.groupby(["repo_name", "pr_number"])["file_path"].apply(set)

    # --- assemble examples: one per spec that has >=1 clean-PR co-change ---
    # Cap per-repo count so a handful of very active repos can't dominate the
    # sample (this is what caused only 7 distinct repos in the first attempt -
    # groupby was returning specs in repo-clustered order, and MAX_EXAMPLES
    # was reached before moving past the first few repos alphabetically).
    MAX_PER_REPO = 4
    examples = []
    seen_spec_ids = set()
    per_repo_count = {}
    groups = list(spec_pr_hits.groupby(["repo_name", "file_path"]))
    import random
    random.Random(42).shuffle(groups)  # fixed seed - reproducible, but not repo-clustered

    bar = tqdm(total=MAX_EXAMPLES, unit="ex", desc="label B", dynamic_ncols=True)
    for (repo_name, file_path), group in groups:
        if per_repo_count.get(repo_name, 0) >= MAX_PER_REPO:
            continue
        spec_id = group["file_url_sha16"].iloc[0]
        if spec_id in seen_spec_ids:
            continue

        files = set()
        for pr_number in group["pr_number"].unique():
            pr_key = (repo_name, pr_number)
            if pr_key in pr_code_by_pr.index:
                files |= pr_code_by_pr[pr_key]
        correct_files = sorted(f for f in files if not is_excluded(f))
        if not correct_files:
            continue  # every co-changed file was a lock/config file - nothing usable left

        pool = candidate_pool(repo_name)
        if len(pool) < MIN_POOL_SIZE or len(pool) > MAX_POOL_SIZE:
            continue
        pool |= set(correct_files)  # guarantee correct files are always inside the pool

        spec_text = spec_text_by_id.get(spec_id)
        if not spec_text:
            continue

        examples.append({
            "spec_id": spec_id,
            "repo_name": repo_name,
            "spec_tool": group["spec_tool"].iloc[0],
            "spec_text": spec_text,
            "candidate_files": sorted(pool),
            "correct_files": correct_files,   # THIS IS LABEL B - the ground truth used here
        })
        seen_spec_ids.add(spec_id)
        per_repo_count[repo_name] = per_repo_count.get(repo_name, 0) + 1
        bar.update(1)
        if len(examples) >= MAX_EXAMPLES:
            break
    bar.close()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_data_sample_labelB.json")
    with open(out_path, "w") as f:
        json.dump(examples, f, indent=2)

    pool_sizes = [len(e["candidate_files"]) for e in examples]
    correct_counts = [len(e["correct_files"]) for e in examples]
    print(f"\nBuilt {len(examples)} examples -> {out_path}")
    print(f"  distinct repos: {len(set(e['repo_name'] for e in examples))}")
    print(f"  correct_files per spec: min={min(correct_counts)}, median={sorted(correct_counts)[len(correct_counts)//2]}, max={max(correct_counts)}")
    print(f"  candidate pool size: min={min(pool_sizes)}, median={sorted(pool_sizes)[len(pool_sizes)//2]}, max={max(pool_sizes)}")

    bad = [e["spec_id"] for e in examples if not set(e["correct_files"]).issubset(set(e["candidate_files"]))]
    print(f"  sanity check - correct_files NOT inside candidate_files: {len(bad)} (should be 0)")


if __name__ == "__main__":
    main()
