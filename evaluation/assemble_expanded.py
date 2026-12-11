"""Assemble dataset/expanded_500 from the pilot records + the expansion records.

Steps (all offline):
  1. Load the 50 pilot records (data_cache/records/pilot, read-only) and the
     450 expansion records (data_cache/records/expanded).
  2. Duplicate checks: no PR twice; an accepted spec_id whose identical
     spec_text was already used by an earlier accepted PR, or an identical
     (spec_text, labels) pair, is rejected as a duplicate. Same spec_id with
     DIFFERENT text (a living spec at different times) is kept and reported.
  3. Repository-disjoint split, balanced on STRICT counts (70/15/15): repos
     with strict examples are placed largest-first into the split with the
     largest remaining deficit; repos without strict examples go to train
     (relaxed examples are only ever used for training, and only from train
     repositories). Saved to splits.json.
  4. Export strict/relaxed/rejected JSONL (path-only dataset); the code store
     gets the pilot's contents copied in (the pilot directory is not modified).
  5. Integrity + length checks (check_dataset), summary.json, README.md.

Usage: python evaluation/assemble_expanded.py [--allow-incomplete]
"""

import hashlib
import json
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_dataset import check
from export_dataset import export
from specmine_pipeline import PROJECT, MAX_LABELS

PILOT_RECORDS = PROJECT / "data_cache" / "records" / "pilot"
EXPANDED_RECORDS = PROJECT / "data_cache" / "records" / "expanded"
PILOT_STORE = PROJECT / "dataset" / "pilot" / "code_store" / "blobs.sqlite"
OUT = PROJECT / "dataset" / "expanded_500"
SAMPLE = Path(__file__).with_name("expanded_sample.json")
PILOT_SAMPLE = Path(__file__).with_name("pilot_sample.json")
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}


def rejection_category(reason: str) -> str:
    if "not our ref" in reason:
        return "history_unavailable (commits no longer on GitHub)"
    if "GitHub API HTTP 404" in reason:
        return "pr_not_found_via_api"
    if "git_timeout" in reason:
        return "git_timeout"
    if reason.startswith("error:"):
        return "other_error"
    return reason


def load_records(allow_incomplete):
    records = []
    for src, sample_file, rec_dir in (("pilot", PILOT_SAMPLE, PILOT_RECORDS),
                                      ("expanded", SAMPLE, EXPANDED_RECORDS)):
        for item in json.loads(sample_file.read_text())["sample"]:
            path = rec_dir / f"{item['repo_name'].replace('/', '__')}__{item['pr_number']}.json"
            if not path.exists():
                if allow_incomplete:
                    continue
                sys.exit(f"missing record {path.name}; finish collection or pass --allow-incomplete")
            rec = json.loads(path.read_text())
            rec["source"] = src
            rec["stratum"] = item["stratum"]
            rec.setdefault("sampling_cell", {"available": item.get("cell_available"),
                                             "taken": item.get("cell_taken")})
            records.append(rec)
    keys = [(r["repo_name"], r["pr_number"]) for r in records]
    assert len(keys) == len(set(keys)), "duplicate PR across pilot and expansion"
    return records


def dedupe(records):
    report = {"duplicate_spec_rejected": [], "same_spec_id_different_text_kept": [],
              "same_text_different_spec_id": []}
    accepted = sorted((r for r in records if r["classification"] != "rejected"),
                      key=lambda r: (r["repo_name"], r["pr_number"]))
    seen_spec, seen_example, by_text = {}, {}, defaultdict(set)
    for r in accepted:
        if r["spec_text"] is None:
            r["classification"] = "rejected"
            r["failed_checks"] = ["null_spec_text"]
            continue
        text_hash = hashlib.sha256(r["spec_text"].encode()).hexdigest()
        labels = tuple(sorted(c["path"] for c in r["correct_files"]))
        key = f"{r['repo_name']}#{r['pr_number']}"
        earlier = seen_spec.get((r["spec_id"], text_hash)) or seen_example.get((r["repo_name"], text_hash, labels))
        if earlier:
            r["classification"] = "rejected"
            r["failed_checks"] = [f"duplicate_of {earlier}"]
            report["duplicate_spec_rejected"].append(key)
            continue
        if any(k[0] == r["spec_id"] for k in seen_spec):
            report["same_spec_id_different_text_kept"].append(key)
        seen_spec[(r["spec_id"], text_hash)] = key
        seen_example[(r["repo_name"], text_hash, labels)] = key
        by_text[text_hash].add(r["spec_id"])
    report["same_text_different_spec_id"] = sum(len(v) > 1 for v in by_text.values())
    return report


def assign_splits(records):
    strict = Counter(r["repo_name"] for r in records if r["classification"] == "strict")
    repos = sorted({r["repo_name"] for r in records if r["classification"] != "rejected"})
    total = sum(strict.values())
    assigned, filled = {}, {s: 0 for s in TARGET}
    for repo in sorted(strict, key=lambda x: (-strict[x], x)):
        split = max(TARGET, key=lambda s: (TARGET[s] * total - filled[s], -list(TARGET).index(s)))
        assigned[repo] = split
        filled[split] += strict[repo]
    for repo in repos:
        assigned.setdefault(repo, "train")
    return assigned


def dist(xs):
    xs = sorted(xs)
    return {"n": len(xs), "median": statistics.median(xs) if xs else None,
            "max": xs[-1] if xs else None, "min": xs[0] if xs else None}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return (round(max(0, c - h), 3), round(min(1, c + h), 3))


def acceptance(records, population):
    """Per-stratum acceptance on the expansion sample: raw rate (Wilson CI) and
    post-stratified rate (each repository cell weighted by its availability)."""
    out = {}
    for s, pop in population.items():
        rs = [r for r in records if r["source"] == "expanded" and r["stratum"] == s]
        row = {"population": pop, "sampled": len(rs)}
        cells = defaultdict(list)
        for r in rs:
            cells[r["repo_name"]].append(r)
        for c in ("strict", "relaxed", "rejected"):
            k = sum(r["classification"] == c for r in rs)
            weight = sum(v[0]["sampling_cell"]["available"] or len(v) for v in cells.values())
            weighted = sum((v[0]["sampling_cell"]["available"] or len(v))
                           * sum(r["classification"] == c for r in v) / len(v) for v in cells.values())
            row[c] = k
            row[f"{c}_rate_raw"] = round(k / len(rs), 3) if rs else None
            row[f"{c}_rate_raw_ci95"] = wilson(k, len(rs))
            row[f"{c}_rate_weighted"] = round(weighted / weight, 3) if weight else None
            row[f"est_{c}_in_population"] = round(pop * weighted / weight) if weight else None
        out[s] = row
    return out


def write_readme(summary):
    s = summary
    sp = s["splits"]
    lines = [
        "# expanded_500: path-only spec-to-code retrieval dataset",
        "",
        "Built from SpecMine. Task: given a historical specification and the paths of the code files that existed",
        "before implementation, rank the existing files that the implementing PR modified or deleted.",
        "",
        "**Retrieval input is path-only**: query = `spec_text`, documents = `candidate_files[*].path_text`.",
        "Source code is stored separately in `code_store/blobs.sqlite` (keyed by `blob_sha`) for later experiments only.",
        "",
        "## Files",
        "",
        "| File | Contents |",
        "|---|---|",
        f"| `strict.jsonl` | {s['counts']['strict']} examples: the exact spec text existed before the first code change (verified in git). Use for evaluation. |",
        f"| `relaxed.jsonl` | {s['counts']['relaxed']} examples: spec appears alongside the implementation. Training only, and only where `split == \"train\"`. |",
        f"| `rejected.jsonl` | {s['counts']['rejected']} PRs with their failed checks. |",
        "| `splits.json` | repository -> split assignment (repository-disjoint). |",
        "| `summary.json` | all counts, rates, length statistics and integrity results. |",
        "| `code_store/blobs.sqlite` | exact pre-change source text, `blob_sha -> content` (not part of the path-only input). |",
        "",
        "## Record fields (strict / relaxed)",
        "",
        "`repo_name`, `pr_number`, `pr_title`, `spec_id`, `spec_path`, `spec_pre_change_path`, `spec_text` (exact historical",
        "text), `spec_text_source` (`commit:path` it was read from), `spec_timing`, `other_spec_ids_in_pr`, `pre_change_commit`",
        "(merge-base of the PR = repository snapshot before implementation), `pr_head_commit`, `candidate_files`",
        "(`path`, `path_text`, `is_test`, `blob_sha`), `correct_files` (`path`, `status` modified|deleted, `is_test`),",
        "`split`, `fingerprint` (hash of candidates + labels; must match across systems), `stratum`, `source` (pilot|expanded),",
        "`manual_review` (e.g. renames with edits).",
        "",
        "## Rules",
        "",
        "- PR must touch the spec and show independent evidence in its **title or branch** (spec change-name tokens,",
        "  spec number, or speckit feature branch); docs/ci/style/build PRs, release/sync PRs and PRs not targeting the",
        "  default branch are rejected; SpecMine's commit-message PR reference is not used (circular for squash merges).",
        "- Candidates: every eligible code file in the full tree at `pre_change_commit` (docs, vendored, build output,",
        "  spec folders, generated, binary, non-UTF-8 and >1 MB files excluded). Test files kept, marked `is_test`.",
        f"- Labels: existing files modified or deleted by the PR (pre-change paths). Added files and pure renames excluded;",
        f"  renames with edits flagged for manual review. Every label must be a candidate. 1..{MAX_LABELS} labels and at least",
        "  one non-test label required.",
        "- Strict: spec text read at the parent of the first PR commit touching any code file; living specs edited",
        "  alongside the code are relaxed. No earlier merged PR / earlier commit may have started the implementation.",
        "",
        "## Splits (repository-disjoint, balanced on strict counts)",
        "",
        "| split | strict | relaxed | repositories |",
        "|---|---|---|---|",
    ] + [f"| {k} | {v['strict']} | {v['relaxed']} | {v['repos']} |" for k, v in sp.items()] + [
        "",
        "Evaluate on `strict` examples of `test` (tune on `val`). Train only on `split == \"train\"` examples",
        "(strict and relaxed). Never train on relaxed examples from val/test repositories.",
        "",
        "## Sampling",
        "",
        f"50 pilot PRs (seed {s['sampling']['pilot_seed']}) + {s['sampling']['expanded_n']} expansion PRs "
        f"(seed {s['sampling']['expanded_seed']}, stratified by metadata category, cap "
        f"{s['sampling']['max_per_repo_per_stratum']} PRs per repository per category), drawn from "
        f"{s['sampling']['eligible_population']} metadata-eligible PRs. Acceptance rates in `summary.json` use the expansion",
        "sample only and are re-weighted by repository cell (post-stratification).",
        "",
        "## Limitations",
        "",
        "- Path-only retrieval cannot see file contents; generic names (`index.ts`, `utils.go`) are hard to separate.",
        "- Strict examples are concentrated in few repositories (spec-driven repos that merge specs before code).",
        "- Labels are what developers changed, which can include incidental edits; PRs are capped at 30 labels.",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(lines))


def main():
    allow_incomplete = "--allow-incomplete" in sys.argv
    records = load_records(allow_incomplete)
    dup_report = dedupe(records)
    split_of = assign_splits(records)
    for r in records:
        if r["classification"] != "rejected":
            r["split"] = split_of[r["repo_name"]]

    # Code store: copy pilot contents in (read-only attach; pilot dir untouched).
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "code_store").mkdir(exist_ok=True)
    # uri=True so the main connection interprets URI filenames, which also lets
    # the ATTACH below honor the read-only 'file:...?mode=ro' pilot store
    # (without it, SQLite treats the whole URI as a literal filename and fails).
    conn = sqlite3.connect(str(OUT / "code_store" / "blobs.sqlite"), uri=True)
    conn.execute("CREATE TABLE IF NOT EXISTS blobs (blob_sha TEXT PRIMARY KEY, content TEXT NOT NULL)")
    conn.execute(f"ATTACH DATABASE 'file:{PILOT_STORE}?mode=ro' AS pilot")
    conn.execute("INSERT OR IGNORE INTO blobs SELECT blob_sha, content FROM pilot.blobs")
    conn.commit()
    conn.execute("DETACH DATABASE pilot")
    conn.close()

    export(records, OUT)
    (OUT / "splits.json").write_text(json.dumps({
        "method": "repository-disjoint; repos with strict examples assigned largest-first to the split with the "
                  "largest remaining strict deficit (targets 70/15/15); repos without strict examples -> train",
        "targets": TARGET, "assignment": dict(sorted(split_of.items()))}, indent=2))
    integrity = check(OUT, with_code=True)

    plan = json.loads(SAMPLE.read_text())
    accepted = [r for r in records if r["classification"] != "rejected"]
    reasons = Counter(rejection_category(f) for r in records if r["classification"] == "rejected"
                      for f in r["failed_checks"])
    splits = {s: {"strict": sum(r["classification"] == "strict" and r["split"] == s for r in accepted),
                  "relaxed": sum(r["classification"] == "relaxed" and r["split"] == s for r in accepted),
                  "repos": sum(v == s for v in split_of.values())} for s in TARGET}
    for s in splits:
        splits[s]["strict_repos"] = len({r["repo_name"] for r in accepted
                                          if r["classification"] == "strict" and r["split"] == s})
    summary = {
        "label": "expanded_500 path-only dataset (pilot + expansion)",
        "processed_prs": len(records),
        "by_source": dict(Counter(r["source"] for r in records)),
        "counts": dict(Counter(r["classification"] for r in records)),
        "counts_by_source": {src: dict(Counter(r["classification"] for r in records if r["source"] == src))
                             for src in ("pilot", "expanded")},
        "acceptance_by_stratum (expansion sample)": acceptance(records, plan["population_by_stratum"]),
        "candidate_files_per_example": {c: dist([len(r["candidate_files"]) for r in accepted
                                                 if r["classification"] == c]) for c in ("strict", "relaxed")},
        "correct_files_per_example": {c: dist([len(r["correct_files"]) for r in accepted
                                               if r["classification"] == c]) for c in ("strict", "relaxed")},
        "deleted_labels": sum(l["status"] == "deleted" for r in accepted for l in r["correct_files"]),
        "missing_ground_truth_files_in_accepted": sum(len(r["checks"]["missing_labels"]) for r in accepted),
        "prs_rejected_for_missing_labels": sum("all_labels_in_candidates" in r["failed_checks"] for r in records),
        "rejection_reasons": reasons.most_common(),
        "spec_timing": {c: dict(Counter(r.get("spec_timing") for r in records if r["classification"] == c))
                        for c in ("strict", "relaxed", "rejected")},
        "duplicates": dup_report,
        "manual_review_flags": {f"{r['repo_name']}#{r['pr_number']}": r["manual_review"]
                                for r in accepted if r.get("manual_review")},
        "splits": splits,
        "sampling": {"pilot_seed": json.loads(PILOT_SAMPLE.read_text())["seed"], "expanded_seed": plan["seed"],
                     "expanded_n": len(plan["sample"]),
                     "max_per_repo_per_stratum": plan.get("max_per_repo_per_stratum"),
                     "eligible_population": sum(plan["population_by_stratum"].values()),
                     "population_by_stratum": plan["population_by_stratum"]},
        "integrity": {"errors": integrity["errors"], "code_store_blobs": integrity["code_store_blobs"],
                      "code_store_lossy_blobs": integrity["code_store_lossy_blobs"],
                      "repos_in_multiple_splits": 0 if not integrity["errors"] else "see errors"},
        "lengths": integrity["report"],
        "cost": {"build_seconds_total": round(sum(r.get("cost", {}).get("seconds", 0) for r in records))},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    write_readme(summary)
    print(json.dumps({k: summary[k] for k in ("processed_prs", "counts", "splits")}, indent=2))
    print("integrity errors:", integrity["errors"] or "none")


if __name__ == "__main__":
    main()
