"""Build records for evaluation/expanded_sample.json (needs GitHub).

Resumable, parallel, and rate-limit aware:
  - each finished PR is saved to data_cache/records/expanded/<repo>__<pr>.json
    and skipped on the next run (interrupt with Ctrl-C at any time);
  - PRs are collected in parallel, grouped by repository (--workers N, default
    8): different repos run on different threads, all PRs of one repo stay on a
    single thread so its git caches are never raced and stay warm;
  - GitHub API responses are cached in data_cache/github_api/;
  - when the API rate limit is reached the run sleeps until the limit resets
    (--no-wait: stop instead) and then continues.
GITHUB_TOKEN is read from the environment by specmine_pipeline.github_pr and
is never printed or stored.

Usage: python evaluation/collect_expanded.py [--no-wait] [--workers N]
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel import parse_workers, run_by_repo
from specmine_pipeline import (PROJECT, BlobStore, GitHubAuthError, GitHubRateLimited,
                               SpecMine, build_example, rejected_record, verify_token)

SAMPLE = Path(__file__).with_name("expanded_sample.json")
RECORDS = PROJECT / "data_cache" / "records" / "expanded"
CODE_STORE = PROJECT / "dataset" / "expanded_500" / "code_store" / "blobs.sqlite"


def record_path(item):
    return RECORDS / f"{item['repo_name'].replace('/', '__')}__{item['pr_number']}.json"


def process_item(item, log, sm, store, wait):
    args = (item["repo_name"], item["pr_number"], item["spec_id"])
    while True:
        try:
            rec = build_example(sm, store, *args, other_spec_ids=item["other_spec_ids"])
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
            rec = rejected_record(*args, f"error: {str(e)[:200]}", item["other_spec_ids"])
            break
    rec["stratum"] = item["stratum"]
    rec["source"] = "expanded"
    rec["sampling_cell"] = {"available": item.get("cell_available"), "taken": item.get("cell_taken")}
    record_path(item).write_text(json.dumps(rec, ensure_ascii=False))
    log(f"{item['repo_name']}#{item['pr_number']} {rec['classification']:<8} "
        f"{rec.get('spec_timing', '-'):<29} {rec['failed_checks']} "
        f"{rec.get('cost', {}).get('seconds', '-')}s")


def main():
    try:
        verify_token()  # fail fast on a missing/placeholder/invalid token
    except GitHubAuthError as e:
        print(f"ERROR: {e}", flush=True)
        return
    wait = "--no-wait" not in sys.argv
    workers = parse_workers(sys.argv)
    plan = json.loads(SAMPLE.read_text())
    RECORDS.mkdir(parents=True, exist_ok=True)
    sm, store = SpecMine(), BlobStore(CODE_STORE)
    sm.current_spec_text("")  # warm the lazy spec-text cache before threads start
    todo = [x for x in plan["sample"] if not record_path(x).exists()]
    done = len(plan["sample"]) - len(todo)
    print(f"{done} already done, {len(todo)} to build with {workers} workers", flush=True)
    ok = run_by_repo(
        todo, lambda item, log: process_item(item, log, sm, store, wait),
        wait=wait, n_workers=workers, desc="expanded",
        total=len(plan["sample"]), initial=done,
    )
    print("COLLECTION COMPLETE" if ok else "STOPPED: rerun to resume.", flush=True)


if __name__ == "__main__":
    main()
