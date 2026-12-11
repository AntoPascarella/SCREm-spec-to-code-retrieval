"""Run the pilot sample (evaluation/pilot_sample.json) through the pipeline.

Resumable: each built record is saved to data_cache/records/pilot/ and
skipped on the next run; GitHub responses are cached in data_cache/github_api/.
If the API rate limit is hit, the run stops cleanly -- rerun later to resume.

Outputs: dataset/pilot/{strict,relaxed,rejected}.jsonl (path-only dataset),
         dataset/pilot/code_store/blobs.sqlite (code contents, kept for later),
         evaluation/pilot_report.json (acceptance, rejections, lengths, cost).
"""

import json
import math
import sys
from collections import Counter
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_dataset import check
from export_dataset import export
from specmine_pipeline import (PROJECT, BlobStore, GitHubAuthError, GitHubRateLimited,
                               SpecMine, build_example, rejected_record, verify_token)

SAMPLE = Path(__file__).with_name("pilot_sample.json")
RECORDS = PROJECT / "data_cache" / "records" / "pilot"
OUT_DIR = PROJECT / "dataset" / "pilot"
REPORT = Path(__file__).with_name("pilot_report.json")


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0, centre - half), 3), round(min(1, centre + half), 3))


def main():
    try:
        verify_token()  # fail fast on a missing/placeholder/invalid token
    except GitHubAuthError as e:
        print(f"ERROR: {e}", flush=True)
        return
    plan = json.loads(SAMPLE.read_text())
    RECORDS.mkdir(parents=True, exist_ok=True)
    sm, store = SpecMine(), BlobStore(OUT_DIR / "code_store" / "blobs.sqlite")
    bar = tqdm(plan["sample"], unit="pr", desc="pilot", dynamic_ncols=True)
    for item in bar:
        path = RECORDS / f"{item['repo_name'].replace('/', '__')}__{item['pr_number']}.json"
        if path.exists():
            continue
        args = (item["repo_name"], item["pr_number"], item["spec_id"])
        try:
            rec = build_example(sm, store, *args, other_spec_ids=item["other_spec_ids"])
        except GitHubAuthError as e:
            bar.write(f"STOPPED (auth): {e}")
            bar.close()
            return
        except GitHubRateLimited as e:
            bar.write(f"STOPPED: {e}. Rerun the same command to resume.")
            bar.close()
            return
        except Exception as e:
            rec = rejected_record(*args, f"error: {str(e)[:200]}", item["other_spec_ids"])
        rec["stratum"] = item["stratum"]
        path.write_text(json.dumps(rec, ensure_ascii=False))
        cost = rec.get("cost", {})
        bar.write(f"{item['repo_name']}#{item['pr_number']} "
                  f"{rec['classification']:<8} {rec.get('spec_timing', '-'):<30} "
                  f"{rec['failed_checks']} {cost.get('seconds', '-')}s {cost.get('repo_cache_mb', '-')}MB")
    bar.close()

    records = [json.loads((RECORDS / f"{x['repo_name'].replace('/', '__')}__{x['pr_number']}.json").read_text())
               for x in plan["sample"]]
    export(records, OUT_DIR)
    integrity = check(OUT_DIR, with_code=True)

    by_stratum = {}
    for s, pop in plan["population_by_stratum"].items():
        rs = [r for r in records if r["stratum"] == s]
        n = len(rs)
        k = Counter(r["classification"] for r in rs)
        by_stratum[s] = {"population": pop, "sampled": n, **{c: k[c] for c in ("strict", "relaxed", "rejected")},
                         "strict_rate_ci95": wilson(k["strict"], n), "relaxed_rate_ci95": wilson(k["relaxed"], n)}
        for c in ("strict", "relaxed"):
            by_stratum[s][f"est_{c}"] = round(pop * k[c] / n) if n else 0
            lo, hi = by_stratum[s][f"{c}_rate_ci95"]
            by_stratum[s][f"est_{c}_range"] = (round(pop * lo), round(pop * hi))

    totals = {c: {"estimate": sum(v[f"est_{c}"] for v in by_stratum.values()),
                  "range": (sum(v[f"est_{c}_range"][0] for v in by_stratum.values()),
                            sum(v[f"est_{c}_range"][1] for v in by_stratum.values()))}
              for c in ("strict", "relaxed")}
    reasons = Counter(f for r in records if r["classification"] == "rejected" for f in r["failed_checks"])
    timings = {c: Counter(r.get("spec_timing") for r in records if r["classification"] == c)
               for c in ("strict", "relaxed", "rejected")}
    costs = [r["cost"]["seconds"] for r in records if "cost" in r]
    report = {
        "seed": plan["seed"], "metadata_funnel": plan["funnel"],
        "classification_by_stratum": by_stratum,
        "population_estimate (metadata-eligible PRs x pilot rate; ranges are per-stratum 95% Wilson bounds summed)": totals,
        "rejection_reasons": reasons.most_common(),
        "spec_timing_by_class": {c: dict(v) for c, v in timings.items()},
        "manual_review": {f"{r['repo_name']}#{r['pr_number']}": r["manual_review"]
                          for r in records if r.get("manual_review")},
        "cost": {"median_seconds": sorted(costs)[len(costs) // 2] if costs else None,
                 "total_seconds": round(sum(costs)),
                 "max_repo_cache_mb": max((r["cost"]["repo_cache_mb"] for r in records if "cost" in r), default=None)},
        "integrity_and_lengths": integrity,
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != "metadata_funnel"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
