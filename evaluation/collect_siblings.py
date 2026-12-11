"""Collect sibling PR records for spec-level grouping.

A "sibling PR" is a merged PR that SpecMine records as touching the same
specification as an accepted PR in our main dataset, but was not itself
collected in the original 500.

For each sibling PR we verify ALL of:
  1. merged  - GitHub confirms the PR was merged
  2. independent_link - spec change-name tokens appear in PR title or branch
  3. feature_pr_type  - PR title is not a docs/ci/style/build commit
  4. at least one eligible non-test code file was modified or deleted

We do NOT check temporal ordering (a sibling may be a later implementation
of the same spec -- that is the point of this collection).

We do NOT enumerate the full candidate tree (we will intersect with the
primary PR's candidate set offline in build_spec_level.py).

Outputs: data_cache/records/siblings/<repo>__<pr>.json
         (one file per PR; script is fully resumable).

PRs are collected in parallel, grouped by repository (--workers N, default 8):
different repos run on different threads, all PRs of one repo stay on a single
thread so its git caches are never raced and stay warm.

Usage: python evaluation/collect_siblings.py [--no-wait] [--workers N]
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel import parse_workers, run_by_repo
from specmine_pipeline import (
    PROJECT, SpecMine, GitHubAuthError, GitHubRateLimited, verify_token,
    github_pr, git, init_repo, parse_diff,
    path_rule, is_test, link_evidence,
    NON_FEATURE_PR_TYPES, CACHE_DIR,
)

MANIFEST = Path(__file__).with_name("sibling_manifest.json")
SIBLINGS_DIR = PROJECT / "data_cache" / "records" / "siblings"


def record_path(item: dict) -> Path:
    return SIBLINGS_DIR / f"{item['repo_name'].replace('/', '__')}__{item['pr_number']}.json"


def collect_sibling(item: dict, sm: SpecMine) -> dict:
    """
    Lightweight collection for one sibling PR.

    Returns a sibling record dict with:
      verified       bool  -- all four checks passed
      failed_checks  list  -- which checks failed (empty if verified)
      correct_files  list  -- eligible modified/deleted pre-change paths
                              (not yet filtered to primary's candidate set;
                               that intersection happens in build_spec_level.py)
      spec_text_at_head str -- spec content at PR head (for version-change detection)
    """
    t0 = time.time()
    repo_name = item["repo_name"]
    pr_number = item["pr_number"]
    spec_id   = item["spec_id"]
    spec_path = item["spec_path"]

    base = {
        "repo_name": repo_name, "pr_number": pr_number,
        "spec_id": spec_id, "spec_path": spec_path,
        "primary_pr_number": item["primary_pr_number"],
    }

    # ── GitHub API ──────────────────────────────────────────────────────────
    try:
        gh = github_pr(repo_name, pr_number)
    except (GitHubAuthError, GitHubRateLimited):
        raise  # let the caller stop/retry: never cache these as a per-PR error
    except Exception as e:
        return {**base, "verified": False,
                "failed_checks": [f"error: {str(e)[:200]}"],
                "correct_files": [], "cost": {"seconds": round(time.time() - t0, 1)}}

    checks: dict = {}
    checks["merged"] = bool(gh.get("merged"))

    # ── Independent link ────────────────────────────────────────────────────
    spec_row = sm.spec_files[sm.spec_files.file_url_sha16 == spec_id]
    feature_branch = spec_row.iloc[0].feature_branch if len(spec_row) else None
    ev = link_evidence(spec_path, feature_branch, gh["title"], gh["head"]["ref"])
    checks["link_evidence"] = ev
    checks["independent_link"] = ev["independent_link"]
    checks["feature_pr_type"] = not NON_FEATURE_PR_TYPES.search(gh["title"])

    failed_early = [k for k in ("merged", "independent_link", "feature_pr_type")
                    if not checks[k]]
    if failed_early:
        return {**base, "pr_title": gh["title"],
                "verified": False, "failed_checks": failed_early,
                "checks": checks, "correct_files": [],
                "cost": {"seconds": round(time.time() - t0, 1)}}

    # ── Git: fetch PR commits and compute diff ───────────────────────────────
    url = f"https://github.com/{repo_name}.git"
    slug = repo_name.replace("/", "__")
    hist = CACHE_DIR / f"{slug}.history"
    snap = CACHE_DIR / f"{slug}.snap"
    base_sha, head_sha = gh["base"]["sha"], gh["head"]["sha"]

    init_repo(hist, url)
    git(hist, "fetch", "-q", "--no-tags", "--filter=blob:none",
        "origin", base_sha, head_sha)
    pre = git(hist, "merge-base", base_sha, head_sha).decode().strip()
    init_repo(snap, url)
    git(snap, "fetch", "-q", "--no-tags", "--depth=1", "origin", pre, head_sha)

    diff_entries = parse_diff(snap, pre, head_sha)

    # ── Labels (eligible modified/deleted files) ─────────────────────────────
    correct_files, label_decisions, manual_review = [], [], []
    for status, similarity, old, new in diff_entries:
        if status in ("A", "C"):
            label_decisions.append({"path": new, "status": status,
                                     "decision": "excluded: added file"})
            continue
        if status == "R":
            if path_rule(old) is not None:
                continue
            if similarity == 100:
                label_decisions.append({"path": old, "new_path": new,
                                         "decision": "excluded: pure rename"})
            else:
                label_decisions.append({"path": old, "new_path": new,
                                         "decision": "excluded: rename with edits -> manual review"})
                manual_review.append(
                    f"rename with changes: {old} -> {new} ({similarity}% similar)")
            continue
        path = old
        rule = path_rule(path)
        if rule is not None:
            label_decisions.append({"path": path, "status": status,
                                     "decision": f"excluded: {rule}"})
            continue
        correct_files.append({"path": path,
                               "status": "modified" if status == "M" else "deleted",
                               "is_test": is_test(path)})
        label_decisions.append({"path": path, "status": status, "decision": "candidate_label"})

    checks["has_code_label"]     = len(correct_files) > 0
    checks["has_non_test_label"] = any(not c["is_test"] for c in correct_files)

    # ── Spec text at PR head (for version-change detection) ──────────────────
    spec_path_at_head = spec_path
    for s, _, old, new in diff_entries:       # track spec renames within this PR
        if s == "R" and old == spec_path:
            spec_path_at_head = new
            break
    raw = git(snap, "show", f"{head_sha}:{spec_path_at_head}", check=False)
    spec_text_at_head = raw.decode("utf-8", "replace") if raw else None

    failed = [k for k in ("merged", "independent_link", "feature_pr_type",
                           "has_non_test_label") if not checks.get(k)]
    verified = not failed

    return {
        **base,
        "pr_title":           gh["title"],
        "pre_change_commit":  pre,
        "pr_head_commit":     head_sha,
        "spec_path_at_head":  spec_path_at_head,
        "spec_text_at_head":  spec_text_at_head,
        "correct_files":      correct_files,
        "label_decisions":    label_decisions,
        "manual_review":      manual_review,
        "checks":             checks,
        "verified":           verified,
        "failed_checks":      failed,
        "cost":               {"seconds": round(time.time() - t0, 1)},
    }


def process_item(item, log, sm, wait):
    while True:
        try:
            rec = collect_sibling(item, sm)
            break
        except GitHubAuthError:
            raise  # fatal: never write a record for a bad/revoked token
        except GitHubRateLimited as e:
            if not wait:
                raise  # parallel runner stops the whole run
            pause = max(30, e.reset_epoch - time.time() + 15)
            log(f"{item['repo_name']}#{item['pr_number']}: rate-limited, sleeping {pause / 60:.1f}m")
            time.sleep(pause)
        except Exception as e:
            rec = {
                "repo_name": item["repo_name"], "pr_number": item["pr_number"],
                "spec_id":   item["spec_id"],   "spec_path": item["spec_path"],
                "primary_pr_number": item["primary_pr_number"],
                "verified": False,
                "failed_checks": [f"error: {str(e)[:200]}"],
                "correct_files": [],
                "cost": {"seconds": 0},
            }
            break

    record_path(item).write_text(json.dumps(rec, ensure_ascii=False))
    v   = "verified" if rec.get("verified") else f"SKIP:{rec['failed_checks'][:1]}"
    nl  = len(rec.get("correct_files", []))
    sec = rec.get("cost", {}).get("seconds", "-")
    log(f"{item['repo_name']}#{item['pr_number']} {v:<40} labels={nl} {sec}s")


def main():
    try:
        verify_token()  # fail fast on a missing/placeholder/invalid token
    except GitHubAuthError as e:
        print(f"ERROR: {e}", flush=True)
        return
    wait    = "--no-wait" not in sys.argv
    workers = parse_workers(sys.argv)
    manifest = json.loads(MANIFEST.read_text())
    SIBLINGS_DIR.mkdir(parents=True, exist_ok=True)

    todo = [item for item in manifest if not record_path(item).exists()]
    done = len(manifest) - len(todo)
    print(f"Sibling manifest: {len(manifest)} total, {done} already done, "
          f"{len(todo)} to collect with {workers} workers", flush=True)

    sm = SpecMine()
    ok = run_by_repo(
        todo, lambda item, log: process_item(item, log, sm, wait),
        wait=wait, n_workers=workers, desc="siblings",
        total=len(manifest), initial=done,
    )
    print("SIBLING COLLECTION COMPLETE" if ok else "STOPPED: rerun to resume.", flush=True)


if __name__ == "__main__":
    main()
