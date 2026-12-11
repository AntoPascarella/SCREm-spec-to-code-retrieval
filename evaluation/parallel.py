"""Parallel-by-repo runner shared by the GitHub collectors.

The collection bottleneck is network git-fetch I/O, one PR at a time. This
runner groups the work by repository and processes many repos concurrently,
while keeping every PR of a single repo on ONE worker thread. That matters for
two reasons:

  * the per-repo bare caches (<slug>.history / <slug>.snap) are not safe for
    concurrent git writes, so a repo must never be touched by two threads;
  * processing a repo's PRs back-to-back keeps those caches warm, so the 2nd..
    nth fetch in a repo is incremental instead of a fresh download.

Rate limiting is not the constraint here (one cached GitHub API call per PR,
far below 5,000/hour), so concurrency does not risk the API budget.
"""

import concurrent.futures as cf
import sys
import threading
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from specmine_pipeline import GitHubAuthError, GitHubRateLimited

DEFAULT_WORKERS = 8


def parse_workers(argv, default=DEFAULT_WORKERS):
    """Read `--workers N` / `-j N` from argv; return N (default if absent)."""
    for flag in ("--workers", "-j"):
        if flag in argv:
            i = argv.index(flag)
            if i + 1 < len(argv):
                return max(1, int(argv[i + 1]))
    return default


def run_by_repo(todo, process_item, *, wait, n_workers, desc, total, initial):
    """Run process_item(item, log) over `todo`, grouped by item['repo_name'].

    process_item does its own record writing and may call log(str) to print a
    line above the progress bar. It may raise GitHubRateLimited to signal the
    budget is exhausted; with wait=False that stops the whole run (rerun to
    resume), with wait=True the caller is expected to sleep-and-retry itself.

    Returns True if the run completed, False if it was stopped by a rate limit.
    """
    groups = defaultdict(list)
    for item in todo:
        groups[item["repo_name"]].append(item)

    bar = tqdm(total=total, initial=initial, unit="pr", desc=desc, dynamic_ncols=True)
    lock = threading.Lock()
    stop = threading.Event()

    def log(line):
        with lock:
            bar.write(line)

    def do_repo(items):
        for item in items:
            if stop.is_set():
                return
            try:
                process_item(item, log)
            except GitHubAuthError as e:
                log(f"STOPPED (auth): {e}")
                stop.set()
                return
            except GitHubRateLimited as e:
                if not wait:
                    log(f"STOPPED: {e}. Rerun to resume.")
                    stop.set()
                    return
                raise  # wait=True: process_item owns the sleep/retry loop
            with lock:
                bar.update(1)

    n_workers = max(1, min(n_workers, len(groups)))
    try:
        with cf.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(do_repo, items) for items in groups.values()]
            for f in cf.as_completed(futures):
                f.result()  # surface any unexpected worker exception
    finally:
        bar.close()
    return not stop.is_set()
