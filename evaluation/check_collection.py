"""One-shot health check for a finished collection run: PASS / FAIL in one line.

Runs three cheap, offline checks (no tokenizer, no network) and prints a
verdict per phase plus an overall result. Exit code 0 = PASS, 1 = FAIL.

  1. Raw records   -- are data_cache/records/{expanded,siblings} real results,
                      not a pile of auth/network errors (the classic bad-token
                      run)? This is the first thing to look at after collecting.
  2. Integrity     -- each built dataset's own integrity report (written by
                      assemble_expanded.py / build_spec_level.py) must have zero
                      errors and zero lossy blobs, cross-checked with an
                      independent repo-disjoint-split and label-in-candidates
                      pass straight off the jsonl.
  3. Distribution  -- counts in the expected ballpark (WARN only: some drift is
                      normal as upstream repos get deleted or force-pushed).

Usage:
  python evaluation/check_collection.py                 # uses config paths
  python evaluation/check_collection.py /path/to/dataset
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from specmine_pipeline import PROJECT

RECORDS = PROJECT / "data_cache" / "records"

# Reference counts from the last known-good build (summary.json). Used only for
# WARN-level ballpark comparison, never to fail the run.
REFERENCE = {
    "expanded_500": {"strict": 150, "relaxed": 292, "rejected": 58},
    "specmine_spec": {"strict": 150, "relaxed": 285, "rejected": 58,
                      "unique_specs": 435, "unique_repos": 115},
}
BALLPARK = 0.30  # WARN if a count is more than ±30% off the reference


class Result:
    def __init__(self):
        self.failed = False

    def line(self, status, msg):
        print(f"  [{status:^4}] {msg}")
        if status == "FAIL":
            self.failed = True


def is_env_error(failed_checks):
    """True if a rejected record failed only on an environmental error
    (auth/network/API), not a genuine content check."""
    fcs = [str(x) for x in failed_checks]
    return bool(fcs) and all(f.startswith("error") for f in fcs)


def phase_records(r: Result):
    print("1. Raw records (data_cache/records/)")
    any_dir = False
    for name in ("expanded", "siblings"):
        d = RECORDS / name
        files = list(d.glob("*.json")) if d.exists() else []
        if not files:
            r.line("SKIP", f"{name}: no records yet")
            continue
        any_dir = True
        klass, auth, net, env = {}, 0, 0, 0
        for f in files:
            rec = json.loads(f.read_text())
            # siblings records use 'verified'; collectors use 'classification'
            c = rec.get("classification") or ("verified" if rec.get("verified") else "rejected")
            klass[c] = klass.get(c, 0) + 1
            fc = rec.get("failed_checks", [])
            joined = " ".join(map(str, fc))
            if "HTTP 401" in joined:
                auth += 1
            elif is_env_error(fc):
                net += 1
        total = len(files)
        real = total - auth - net
        if auth:
            r.line("FAIL", f"{name}: {auth}/{total} records are HTTP 401 — bad/placeholder "
                            f"token. Delete data_cache/records/{name} and rerun with a real token.")
        elif real == 0:
            r.line("FAIL", f"{name}: 0/{total} records are real results (all errors).")
        elif net / total > 0.10:
            r.line("WARN", f"{name}: {net}/{total} network/API errors (>10%) — flaky run; "
                           f"rerun to let resumable collection retry them.")
        else:
            r.line("PASS", f"{name}: {total} records, {klass}, {net} transient errors")
    if not any_dir:
        r.line("SKIP", "no record directories — nothing collected yet")


def load_rows(ds: Path):
    rows = []
    for g in ("strict", "relaxed"):
        p = ds / f"{g}.jsonl"
        if p.exists():
            rows += [(g, json.loads(l)) for l in p.read_text().splitlines() if l.strip()]
    return rows


def phase_integrity(r: Result, ds: Path, label: str):
    print(f"2. Integrity — {label} ({ds})")
    if not (ds / "strict.jsonl").exists():
        r.line("SKIP", "not built yet (no strict.jsonl)")
        return

    # (a) the build's own integrity verdict
    for fname in ("integrity_report.json", "summary.json"):
        rep = ds / fname
        if rep.exists():
            data = json.loads(rep.read_text())
            integ = data.get("integrity", data)  # summary nests it under 'integrity'
            errs = integ.get("errors", [])
            n = integ.get("error_count", len(errs))
            lossy = integ.get("code_store_lossy_blobs")
            if n:
                r.line("FAIL", f"{fname}: {n} integrity errors, e.g. {errs[:2]}")
            else:
                r.line("PASS", f"{fname}: 0 integrity errors")
            if lossy:
                r.line("FAIL", f"{fname}: {lossy} lossy blobs (content != git sha)")
            elif lossy == 0:
                r.line("PASS", f"{fname}: 0 lossy blobs")
            break
    else:
        r.line("WARN", "no integrity_report.json / summary.json to read")

    # (b) independent spot-checks straight off the jsonl (no deps)
    rows = load_rows(ds)
    repo_split, label_viol, split_viol, dup = {}, 0, 0, 0
    seen = set()
    for g, row in rows:
        sp = row.get("split")
        if sp not in ("train", "val", "test"):
            split_viol += 1
        if repo_split.setdefault(row["repo_name"], sp) != sp:
            r.line("FAIL", f"repo {row['repo_name']} appears in two splits (data leakage)")
        # PR-level rows key on pr_number; spec-level rows key on spec_id
        key = (row["repo_name"], row.get("pr_number") or row.get("spec_id"))
        if key in seen:
            dup += 1
        seen.add(key)
        cand = {c["path"] for c in row["candidate_files"]}
        label_viol += sum(lab["path"] not in cand for lab in row["correct_files"])
    r.line("PASS" if not label_viol else "FAIL",
           f"labels-in-candidates: {label_viol} violations over {len(rows)} examples")
    r.line("PASS" if not dup else "FAIL", f"duplicate (repo,PR/spec): {dup}")
    if split_viol:
        r.line("FAIL", f"{split_viol} examples with a missing/invalid split")


def phase_distribution(r: Result, ds: Path, label: str):
    print(f"3. Distribution — {label}")
    summ = ds / "summary.json"
    if not summ.exists():
        r.line("SKIP", "no summary.json")
        return
    s = json.loads(summ.read_text())
    counts = s.get("counts", {})
    ref = REFERENCE.get(label, {})
    for key in ("strict", "relaxed", "rejected"):
        got, exp = counts.get(key), ref.get(key)
        if got is None or not exp:
            continue
        off = abs(got - exp) / exp
        status = "PASS" if off <= BALLPARK else "WARN"
        r.line(status, f"{key}: {got} (ref ~{exp}, {off*100:.0f}% off)")
    for key in ("unique_specs", "unique_repos"):
        got, exp = s.get(key), ref.get(key)
        if got is None or not exp:
            continue
        off = abs(got - exp) / exp
        r.line("PASS" if off <= BALLPARK else "WARN", f"{key}: {got} (ref ~{exp})")


def main():
    override = next((a for a in sys.argv[1:] if not a.startswith("-")), None)
    root = Path(override).expanduser() if override else config.DATASET_ROOT
    print(f"Checking collection under: {root}\n")

    r = Result()
    phase_records(r)
    print()
    for label, ds in (("expanded_500", root / "expanded_500"),
                      ("specmine_spec", root / "specmine_spec")):
        phase_integrity(r, ds, label)
        print()
    for label, ds in (("expanded_500", root / "expanded_500"),
                      ("specmine_spec", root / "specmine_spec")):
        phase_distribution(r, ds, label)
        print()

    verdict = "FAIL" if r.failed else "PASS"
    print(f"==> OVERALL: {verdict}")
    sys.exit(1 if r.failed else 0)


if __name__ == "__main__":
    main()
