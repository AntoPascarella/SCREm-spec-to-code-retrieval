"""Build specification-level retrieval examples.

Takes all collected PR records (500 original + sibling PRs) and groups them
into one retrieval example per specification.

For each specification:
  - Primary PR:    the lowest-numbered accepted PR for that (repo, spec_id)
                   (for per-change specs this is always the earliest implementation;
                    for living specs it is the earliest collected implementation).
  - Candidate set: candidate_files from the primary PR's pre_change_commit.
                   This is the fixed snapshot used for ALL retrieval evaluation.
  - Correct files: union of eligible modified/deleted files across the primary
                   PR and all verified sibling PRs, RESTRICTED to paths that
                   existed in the primary candidate set.
                   Files added by earlier PRs and modified by later ones are
                   automatically excluded because they were not in the primary
                   snapshot.

Classification at spec level inherits from the primary PR.
Splits are repository-disjoint (same hash rule as the PR-level dataset).

Outputs (all in dataset/specmine_spec/):
  strict.jsonl / relaxed.jsonl / rejected.jsonl
  splits.json, summary.json, integrity_report.json
  pr_to_spec.json, manual_review_report.json, README.md

Usage:
  python evaluation/build_spec_level.py [--allow-incomplete]
"""

import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from specmine_pipeline import PROJECT, MAX_LABELS

PILOT_REC   = PROJECT / "data_cache" / "records" / "pilot"
EXPANDED_REC= PROJECT / "data_cache" / "records" / "expanded"
SIBLINGS_REC= PROJECT / "data_cache" / "records" / "siblings"
OUT         = PROJECT / "dataset" / "specmine_spec"
MANIFEST    = Path(__file__).with_name("sibling_manifest.json")

# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_primary_records(allow_incomplete: bool):
    """Load all 500 original PR records (pilot + expanded)."""
    records = []
    for d in (PILOT_REC, EXPANDED_REC):
        for f in sorted(d.glob("*.json")):
            records.append(json.loads(f.read_text()))
    print(f"Loaded {len(records)} primary records "
          f"({sum(1 for r in records if r['classification']!='rejected')} accepted, "
          f"{sum(1 for r in records if r['classification']=='rejected')} rejected)")
    return records


def load_sibling_records(allow_incomplete: bool):
    """Load all collected sibling records."""
    manifest = json.loads(MANIFEST.read_text())
    siblings = []
    missing  = []
    for item in manifest:
        path = SIBLINGS_REC / f"{item['repo_name'].replace('/','__')}__{item['pr_number']}.json"
        if path.exists():
            siblings.append(json.loads(path.read_text()))
        else:
            missing.append(f"{item['repo_name']}#{item['pr_number']}")
    if missing and not allow_incomplete:
        sys.exit(f"{len(missing)} sibling records missing. "
                 f"Run collect_siblings.py or pass --allow-incomplete.\n"
                 f"First few: {missing[:5]}")
    if missing:
        print(f"WARNING: {len(missing)} sibling records missing (--allow-incomplete set)")
    print(f"Loaded {len(siblings)} sibling records "
          f"({sum(1 for s in siblings if s.get('verified')) } verified, "
          f"{sum(1 for s in siblings if not s.get('verified'))} not-verified)")
    return siblings


# ─────────────────────────────────────────────────────────────────────────────
# Spec-level grouping
# ─────────────────────────────────────────────────────────────────────────────

def spec_fingerprint(candidates, correct_files) -> str:
    return hashlib.sha256(json.dumps({
        "candidates": sorted((c["path"], c["blob_sha"]) for c in candidates),
        "labels":     sorted((c["path"], c["status"])    for c in correct_files),
    }).encode()).hexdigest()[:16]


def build_spec_example(primary: dict, verified_siblings: list,
                       all_siblings_for_spec: list) -> dict:
    """
    Merge one primary PR record with zero or more verified sibling records
    into a single specification-level retrieval example.

    Parameters
    ----------
    primary              : accepted PR record from the original 500
    verified_siblings    : sibling records that passed all four verification checks
    all_siblings_for_spec: ALL sibling records for this spec (including not-verified),
                           used only for the audit trail in sibling_prs
    """
    initial_candidates   = {c["path"] for c in primary["candidate_files"]}
    seen_paths: set      = set()
    union_correct: list  = []
    spec_text_versions   = set()
    if primary.get("spec_text"):
        spec_text_versions.add(primary["spec_text"])

    # ── Primary PR labels first ───────────────────────────────────────────
    for f in primary.get("correct_files", []):
        if f["path"] not in seen_paths:
            union_correct.append({**f, "source_pr": primary["pr_number"]})
            seen_paths.add(f["path"])

    # ── Verified siblings, in PR-number order ─────────────────────────────
    sibling_pr_info = []
    for sib in sorted(all_siblings_for_spec, key=lambda x: x["pr_number"]):
        if not sib.get("verified"):
            sibling_pr_info.append({
                "pr_number":           sib["pr_number"],
                "pr_title":            sib.get("pr_title", ""),
                "verification_status": "not_verified",
                "failed_checks":       sib.get("failed_checks", []),
                "contributed_labels":  [],
                "spec_text_changed":   False,
            })
            continue

        contributed = []
        for f in sib.get("correct_files", []):
            if f["path"] in initial_candidates and f["path"] not in seen_paths:
                union_correct.append({**f, "source_pr": sib["pr_number"]})
                seen_paths.add(f["path"])
                contributed.append(f["path"])

        head_text    = sib.get("spec_text_at_head")
        spec_changed = (head_text is not None
                        and head_text != primary.get("spec_text"))
        if head_text:
            spec_text_versions.add(head_text)

        sibling_pr_info.append({
            "pr_number":           sib["pr_number"],
            "pr_title":            sib.get("pr_title", ""),
            "verification_status": "verified",
            "contributed_labels":  contributed,
            "spec_text_changed":   spec_changed,
        })

    n_verified_siblings = sum(
        1 for s in sibling_pr_info if s["verification_status"] == "verified")

    # ── Integrity: every label must be in candidate set ───────────────────
    bad_labels = [f["path"] for f in union_correct
                  if f["path"] not in initial_candidates]

    manual = (primary.get("manual_review") or []) + [
        f"PR#{s['pr_number']}: {m}"
        for s in all_siblings_for_spec
        for m in s.get("manual_review", [])
    ]
    if bad_labels:
        manual.append(f"INTEGRITY ERROR: labels not in candidates: {bad_labels}")

    return {
        "spec_id":              primary["spec_id"],
        "repo_name":            primary["repo_name"],
        "spec_path":            primary["spec_path"],
        "spec_pre_change_path": primary.get("spec_pre_change_path"),
        "spec_text":            primary.get("spec_text"),
        "spec_text_source":     primary.get("spec_text_source"),
        "spec_timing":          primary.get("spec_timing"),
        "classification":       primary["classification"],
        "split":                primary.get("split"),
        "primary_pr": {
            "pr_number":        primary["pr_number"],
            "pr_title":         primary.get("pr_title", ""),
            "pre_change_commit":primary.get("pre_change_commit"),
            "pr_head_commit":   primary.get("pr_head_commit"),
            "classification":   primary["classification"],
            "source":           primary.get("source"),
            "stratum":          primary.get("stratum"),
        },
        "sibling_prs":          sibling_pr_info,
        "candidate_files":      primary["candidate_files"],
        "correct_files":        union_correct,
        "fingerprint":          spec_fingerprint(primary["candidate_files"], union_correct),
        "n_implementation_prs": 1 + n_verified_siblings,
        "n_spec_text_versions": len(spec_text_versions),
        "integrity_ok":         not bad_labels,
        "integrity_errors":     bad_labels,
        "manual_review":        manual,
        # Preserve original PR-level stats for reference
        "primary_pr_counts":    primary.get("counts", {}),
    }


def group_records(primary_records: list, sibling_records: list):
    """
    Group primary records and siblings by (repo_name, spec_id).

    Returns:
      spec_examples  : list of spec-level records (accepted)
      rejected_prs   : list of primary records that were rejected
    """
    # Index siblings by (repo_name, spec_id)
    sib_by_spec: dict = defaultdict(list)
    for s in sibling_records:
        sib_by_spec[(s["repo_name"], s["spec_id"])].append(s)

    # Group primary records by (repo_name, spec_id).
    # Pipeline edge case: accepted records with null spec_text are unusable —
    # reclassify them as rejected (same fix applied in assemble_expanded.py).
    spec_groups: dict = defaultdict(list)
    rejected_prs      = []
    for r in primary_records:
        if r["classification"] == "rejected":
            rejected_prs.append(r)
        elif r.get("spec_text") is None:
            r = dict(r)
            r["classification"] = "rejected"
            r["failed_checks"]  = r.get("failed_checks", []) + ["null_spec_text"]
            rejected_prs.append(r)
        else:
            spec_groups[(r["repo_name"], r["spec_id"])].append(r)

    spec_examples = []
    for (repo, sid), recs in sorted(spec_groups.items()):
        # Primary = lowest pr_number among accepted records for this spec
        primary = min(recs, key=lambda x: x["pr_number"])

        # All siblings for this spec (verified + not-verified)
        all_sibs     = sib_by_spec.get((repo, sid), [])
        # Siblings from the original 500 that are NOT the primary
        # (relevant for the 5 multi-PR living specs already in our dataset)
        extra_primaries = [r for r in recs if r["pr_number"] != primary["pr_number"]]
        # Convert those extra collected PRs into sibling-style records
        converted = []
        for ep in extra_primaries:
            head_text = None
            if ep.get("checks", {}).get("spec_text_equals_pr_head_version") is False:
                head_text = ep.get("spec_text")  # best proxy we have
            # Build a sibling-compatible dict
            ep_sib = {
                "repo_name":        ep["repo_name"],
                "pr_number":        ep["pr_number"],
                "spec_id":          ep["spec_id"],
                "spec_path":        ep["spec_path"],
                "primary_pr_number":primary["pr_number"],
                "pr_title":         ep.get("pr_title", ""),
                "pre_change_commit":ep.get("pre_change_commit"),
                "pr_head_commit":   ep.get("pr_head_commit"),
                "spec_text_at_head":head_text,
                "correct_files":    ep.get("correct_files", []),
                "manual_review":    ep.get("manual_review", []),
                "verified":         True,   # passed full pipeline
                "failed_checks":    [],
            }
            converted.append(ep_sib)

        # Merge: collected siblings (converted) + manifest siblings
        combined_sibs = converted + all_sibs
        verified_sibs = [s for s in combined_sibs if s.get("verified")]

        spec_examples.append(
            build_spec_example(primary, verified_sibs, combined_sibs))

    return spec_examples, rejected_prs


# ─────────────────────────────────────────────────────────────────────────────
# Integrity checks
# ─────────────────────────────────────────────────────────────────────────────

def integrity_check(spec_examples: list) -> dict:
    errors = []
    for ex in spec_examples:
        cand_paths = {c["path"] for c in ex["candidate_files"]}
        label_paths = {f["path"] for f in ex["correct_files"]}

        # Every label in candidates
        bad = label_paths - cand_paths
        if bad:
            errors.append({
                "spec_id": ex["spec_id"], "repo": ex["repo_name"],
                "error": "label_not_in_candidates",
                "paths": sorted(bad),
            })

        # No duplicate labels
        if len(label_paths) != len(ex["correct_files"]):
            errors.append({
                "spec_id": ex["spec_id"], "repo": ex["repo_name"],
                "error": "duplicate_label_paths",
            })

        # spec_text not None for accepted
        if ex["classification"] != "rejected" and ex.get("spec_text") is None:
            errors.append({
                "spec_id": ex["spec_id"], "repo": ex["repo_name"],
                "error": "null_spec_text",
            })

    # No repo appears in multiple splits
    repo_splits: dict = defaultdict(set)
    for ex in spec_examples:
        if ex.get("split"):
            repo_splits[ex["repo_name"]].add(ex["split"])
    multi_split = {r: sorted(s) for r, s in repo_splits.items() if len(s) > 1}
    if multi_split:
        errors.append({"error": "repo_in_multiple_splits", "repos": multi_split})

    # No duplicate (repo, spec_id)
    keys = [(ex["repo_name"], ex["spec_id"]) for ex in spec_examples]
    if len(keys) != len(set(keys)):
        errors.append({"error": "duplicate_spec_examples"})

    return {
        "errors":      errors,
        "error_count": len(errors),
        "checked":     len(spec_examples),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Export
# ─────────────────────────────────────────────────────────────────────────────

def export(spec_examples: list, rejected_prs: list, out: Path):
    out.mkdir(parents=True, exist_ok=True)

    strict_ex  = [e for e in spec_examples if e["classification"] == "strict"]
    relaxed_ex = [e for e in spec_examples if e["classification"] == "relaxed"]

    for name, items in (("strict", strict_ex), ("relaxed", relaxed_ex)):
        (out / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in items) + "\n"
        )

    # Rejected: keep original PR-level records (unchanged)
    (out / "rejected.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rejected_prs) + "\n"
    )

    return len(strict_ex), len(relaxed_ex), len(rejected_prs)


# ─────────────────────────────────────────────────────────────────────────────
# Summary statistics
# ─────────────────────────────────────────────────────────────────────────────

def dist(xs):
    xs = sorted(xs)
    if not xs:
        return {"n": 0}
    return {
        "n":      len(xs),
        "min":    xs[0],
        "median": statistics.median(xs),
        "p90":    xs[int(len(xs) * 0.9)],
        "max":    xs[-1],
    }


def build_summary(spec_examples: list, rejected_prs: list,
                  primary_records: list, integrity: dict) -> dict:
    accepted = [e for e in spec_examples if e["classification"] != "rejected"]
    strict   = [e for e in accepted if e["classification"] == "strict"]
    relaxed  = [e for e in accepted if e["classification"] == "relaxed"]

    multi_pr = [e for e in accepted if e["n_implementation_prs"] > 1]
    multi_pr_verified_labels = sum(
        sum(1 for f in e["correct_files"] if f.get("source_pr") != e["primary_pr"]["pr_number"])
        for e in multi_pr
    )

    splits = {}
    for s in ("train", "val", "test"):
        s_ex = [e for e in accepted if e.get("split") == s]
        splits[s] = {
            "strict":  sum(1 for e in s_ex if e["classification"] == "strict"),
            "relaxed": sum(1 for e in s_ex if e["classification"] == "relaxed"),
            "repos":   len({e["repo_name"] for e in s_ex}),
        }

    # Per-repo stats
    repo_spec_count = Counter(e["repo_name"] for e in accepted)

    return {
        "label":              "specmine_spec path-only spec-level dataset",
        "source_prs":         len(primary_records),
        "unique_specs":       len(spec_examples),
        "unique_repos":       len({e["repo_name"] for e in spec_examples}),
        "counts": {
            "strict":  len(strict),
            "relaxed": len(relaxed),
            "rejected":len(rejected_prs),
        },
        "multi_pr": {
            "specs_with_2plus_prs":    len(multi_pr),
            "specs_with_1_pr":         len(accepted) - len(multi_pr),
            "max_prs_per_spec":        max((e["n_implementation_prs"] for e in accepted), default=0),
            "total_sibling_prs_used":  sum(e["n_implementation_prs"] - 1 for e in accepted),
            "extra_labels_from_siblings": multi_pr_verified_labels,
        },
        "candidates_per_example": {
            "strict":  dist([len(e["candidate_files"]) for e in strict]),
            "relaxed": dist([len(e["candidate_files"]) for e in relaxed]),
        },
        "labels_per_example": {
            "strict":  dist([len(e["correct_files"]) for e in strict]),
            "relaxed": dist([len(e["correct_files"]) for e in relaxed]),
        },
        "spec_text_versions": {
            "specs_with_1_version": sum(1 for e in accepted if e.get("n_spec_text_versions", 1) == 1),
            "specs_with_2plus_versions": sum(1 for e in accepted if e.get("n_spec_text_versions", 1) > 1),
        },
        "splits":    splits,
        "integrity": integrity,
        "top_repos_by_spec_count": repo_spec_count.most_common(20),
    }


# ─────────────────────────────────────────────────────────────────────────────
# PR-to-spec mapping
# ─────────────────────────────────────────────────────────────────────────────

def build_pr_to_spec(spec_examples: list, rejected_prs: list) -> dict:
    mapping = {}
    for ex in spec_examples:
        pr_key = f"{ex['repo_name']}#{ex['primary_pr']['pr_number']}"
        mapping[pr_key] = {
            "spec_id":    ex["spec_id"],
            "role":       "primary",
            "classification": ex["classification"],
        }
        for sib in ex.get("sibling_prs", []):
            sib_key = f"{ex['repo_name']}#{sib['pr_number']}"
            mapping[sib_key] = {
                "spec_id":    ex["spec_id"],
                "role":       "sibling",
                "verification_status": sib["verification_status"],
            }
    for r in rejected_prs:
        pr_key = f"{r['repo_name']}#{r['pr_number']}"
        mapping[pr_key] = {
            "spec_id":    r.get("spec_id", ""),
            "role":       "rejected_primary",
            "failed_checks": r.get("failed_checks", []),
        }
    return mapping


# ─────────────────────────────────────────────────────────────────────────────
# Manual review report
# ─────────────────────────────────────────────────────────────────────────────

def build_manual_review_report(spec_examples: list) -> dict:
    report = {}
    for ex in spec_examples:
        reviews = ex.get("manual_review", [])
        if reviews:
            report[f"{ex['repo_name']}#{ex['primary_pr']['pr_number']}"] = reviews
    return report


# ─────────────────────────────────────────────────────────────────────────────
# README
# ─────────────────────────────────────────────────────────────────────────────

def write_readme(summary: dict, out: Path):
    s  = summary
    sp = s["splits"]
    lines = [
        "# specmine_spec: specification-level path-only retrieval dataset",
        "",
        "Each example corresponds to ONE specification. If a specification was implemented",
        "across multiple PRs, their code changes are merged into a single ground truth.",
        "",
        "**Task**: given `spec_text` (query) and `candidate_files[*].path_text` (documents),",
        "rank the files that implement the specification.",
        "",
        "## Construction",
        "",
        "Built from 500 PR records (pilot + expanded_500) plus sibling PR collection.",
        "",
        "1. **Primary PR**: lowest-numbered accepted PR for each (repo, spec_id).",
        "2. **Candidate set**: all eligible code files at the primary PR's `pre_change_commit`.",
        "3. **Sibling PRs**: additional merged PRs touching the same spec, verified by:",
        "   independent link (spec tokens in PR title/branch), merged status,",
        "   feature PR type, and ≥1 non-test code label in the initial candidate set.",
        "4. **Ground truth**: union of modified/deleted files across primary + verified siblings,",
        "   restricted to paths present in the primary candidate set.",
        "5. **Spec text**: from the primary PR (pre-implementation for strict examples).",
        "",
        "## Counts",
        "",
        f"| | strict | relaxed | rejected (PR-level) |",
        f"|---|---|---|---|",
        f"| examples | {s['counts']['strict']} | {s['counts']['relaxed']} | {s['counts']['rejected']} |",
        "",
        f"Unique specifications: {s['unique_specs']}  |  Unique repos: {s['unique_repos']}",
        "",
        f"Specs with 1 implementation PR:  {s['multi_pr']['specs_with_1_pr']}",
        f"Specs with 2+ implementation PRs: {s['multi_pr']['specs_with_2plus_prs']}  "
        f"(max {s['multi_pr']['max_prs_per_spec']})",
        f"Extra labels from sibling PRs: {s['multi_pr']['extra_labels_from_siblings']}",
        "",
        "## Splits",
        "",
        "| split | strict | relaxed | repos |",
        "|---|---|---|---|",
    ] + [
        f"| {k} | {v['strict']} | {v['relaxed']} | {v['repos']} |"
        for k, v in sp.items()
    ] + [
        "",
        "## Files",
        "",
        "| File | Contents |",
        "|---|---|",
        f"| `strict.jsonl` | {s['counts']['strict']} spec-level strict examples |",
        f"| `relaxed.jsonl` | {s['counts']['relaxed']} spec-level relaxed examples |",
        f"| `rejected.jsonl` | {s['counts']['rejected']} rejected PR records (unchanged) |",
        "| `splits.json` | repository → split assignment |",
        "| `summary.json` | full statistics |",
        "| `integrity_report.json` | integrity check results |",
        "| `pr_to_spec.json` | PR-number → spec_id + role mapping |",
        "| `manual_review_report.json` | flags for manual review |",
        "",
        "## Key record fields",
        "",
        "`spec_id`, `repo_name`, `spec_path`, `spec_text`, `spec_timing`,",
        "`classification`, `split`, `primary_pr` (pr_number, pre_change_commit, ...),",
        "`sibling_prs` (pr_number, verification_status, contributed_labels, spec_text_changed),",
        "`candidate_files` (path, path_text, is_test, blob_sha),",
        "`correct_files` (path, status, is_test, **source_pr**),",
        "`n_implementation_prs`, `n_spec_text_versions`, `fingerprint`.",
        "",
        "## Code store",
        "",
        "Source code is in `../expanded_500/code_store/blobs.sqlite` (same blob_shas).",
        "No new blobs are added; sibling PRs only contribute labels that existed in",
        "the primary candidate snapshot.",
    ]
    (out / "README.md").write_text("\n".join(lines))


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    allow_incomplete = "--allow-incomplete" in sys.argv

    primary_records = load_primary_records(allow_incomplete)
    sibling_records = load_sibling_records(allow_incomplete)

    print("Grouping by (repo, spec_id)...", flush=True)
    spec_examples, rejected_prs = group_records(primary_records, sibling_records)

    print(f"Spec-level examples: {len(spec_examples)} accepted + {len(rejected_prs)} rejected PRs")

    integrity = integrity_check(spec_examples)
    if integrity["errors"]:
        print(f"INTEGRITY ERRORS: {len(integrity['errors'])}")
        for e in integrity["errors"][:5]:
            print(f"  {e}")
    else:
        print("Integrity: OK")

    n_strict, n_relaxed, n_rejected = export(spec_examples, rejected_prs, OUT)
    summary = build_summary(spec_examples, rejected_prs, primary_records, integrity)
    pr_to_spec = build_pr_to_spec(spec_examples, rejected_prs)
    manual_review = build_manual_review_report(spec_examples)

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    (OUT / "integrity_report.json").write_text(
        json.dumps(integrity, indent=2, ensure_ascii=False))
    (OUT / "pr_to_spec.json").write_text(
        json.dumps(pr_to_spec, indent=2, ensure_ascii=False))
    (OUT / "manual_review_report.json").write_text(
        json.dumps(manual_review, indent=2, ensure_ascii=False))

    # Splits JSON
    splits_info = {}
    for ex in spec_examples:
        repo = ex["repo_name"]
        if repo not in splits_info and ex.get("split"):
            splits_info[repo] = ex["split"]
    (OUT / "splits.json").write_text(
        json.dumps({"method": "repository-disjoint hash (sha256 mod 100)",
                    "assignment": dict(sorted(splits_info.items()))}, indent=2))

    write_readme(summary, OUT)

    print()
    print(json.dumps({
        "unique_specs":   len(spec_examples),
        "unique_repos":   summary["unique_repos"],
        "counts":         summary["counts"],
        "multi_pr":       summary["multi_pr"],
        "splits":         summary["splits"],
        "integrity_errors": integrity["error_count"],
    }, indent=2))

    # ── Print 3 representative examples ──────────────────────────────────────
    accepted = [e for e in spec_examples if e["classification"] != "rejected"]
    multi    = [e for e in accepted if e["n_implementation_prs"] > 1]
    singles  = [e for e in accepted if e["n_implementation_prs"] == 1]

    print("\n" + "═"*70)
    print("EXAMPLE 1 — multi-PR spec (most sibling contributions)")
    print("═"*70)
    if multi:
        ex = max(multi, key=lambda e: e["n_implementation_prs"])
        _print_example(ex)

    print("\n" + "═"*70)
    print("EXAMPLE 2 — strict single-PR spec")
    print("═"*70)
    strict_single = [e for e in singles if e["classification"] == "strict"]
    if strict_single:
        _print_example(strict_single[0])

    print("\n" + "═"*70)
    print("EXAMPLE 3 — relaxed single-PR spec")
    print("═"*70)
    relaxed_single = [e for e in singles if e["classification"] == "relaxed"]
    if relaxed_single:
        _print_example(relaxed_single[0])


def _print_example(ex: dict):
    print(f"  repo:           {ex['repo_name']}")
    print(f"  spec_id:        {ex['spec_id']}")
    print(f"  spec_path:      {ex['spec_path']}")
    print(f"  classification: {ex['classification']}")
    print(f"  split:          {ex['split']}")
    print(f"  spec_timing:    {ex['spec_timing']}")
    print(f"  primary_pr:     #{ex['primary_pr']['pr_number']} "
          f"({ex['primary_pr']['pr_title'][:60]})")
    if ex.get("sibling_prs"):
        for s in ex["sibling_prs"]:
            status = s["verification_status"]
            contrib = s.get("contributed_labels", [])
            changed = " [spec_text_changed]" if s.get("spec_text_changed") else ""
            print(f"  sibling_pr:     #{s['pr_number']} {status} "
                  f"+{len(contrib)} labels{changed}")
    print(f"  candidates:     {len(ex['candidate_files'])}")
    print(f"  correct_files:  {len(ex['correct_files'])}")
    for f in ex["correct_files"][:6]:
        src = f" [PR#{f['source_pr']}]" if "source_pr" in f else ""
        print(f"    {f['status']:8s}  {f['path']}{src}")
    if len(ex["correct_files"]) > 6:
        print(f"    ... {len(ex['correct_files'])-6} more")
    if ex.get("spec_text"):
        print(f"  spec_text[:120]: {repr(ex['spec_text'][:120])}")
    print(f"  n_implementation_prs: {ex['n_implementation_prs']}")
    print(f"  n_spec_text_versions: {ex.get('n_spec_text_versions', 1)}")
    print(f"  integrity_ok:   {ex.get('integrity_ok', True)}")


if __name__ == "__main__":
    main()
