"""Run build_example() on the validation set and print a summary table."""

import json
import traceback
from pathlib import Path

from specmine_pipeline import PROJECT, BlobStore, SpecMine, build_example
from export_dataset import export

EXAMPLES = [
    # (repo, pr, spec_id) -- the 5 examples examined earlier
    ("kalbasit/ncps", 1318, "002b256cbe1cc743"),
    ("smart-mcp-proxy/mcpproxy-go", 585, "000c8bf235eb04c7"),
    ("victorGPT/vibeusage", 74, "00119d9665dd4905"),
    ("igamenovoer/houmao", 10, "0018f448776899ed"),
    ("zhukunpenglinyutong/desktop-cc-gui", 406, "002978d115a9c043"),
    # deletion test: PR deletes an existing code file
    ("BlackBeltTechnology/pi-agent-dashboard", 146, "21698ef679758878"),
    # strict-path probes: spec existed before the PR (renamed/modified, not added)
    ("BlackBeltTechnology/pi-agent-dashboard", 78, "6512c29d6bef9fa3"),
    ("Soju06/codex-lb", 1115, "7e6c74fba5b06f08"),
    ("kniwase/WebComPy", 158, "6b7d9d7c501c45a3"),
]


def main():
    sm, store = SpecMine(), BlobStore(PROJECT / "dataset" / "validation" / "code_store" / "blobs.sqlite")
    records, rows = [], []
    for repo, pr, spec_id in EXAMPLES:
        print(f"--- {repo} #{pr}", flush=True)
        try:
            rec = build_example(sm, store, repo, pr, spec_id)
        except Exception as e:
            traceback.print_exc()
            rows.append((repo, pr, "-", "-", "-", "-", "error", f"rejected ({type(e).__name__})"))
            continue
        records.append(rec)
        v = c = rec
        rel_ok = all(c["checks"][k] for k in ("pr_merged", "pr_touches_spec", "independent_link",
                                    "not_release_or_sync_pr"))
        rows.append((repo, pr, v["counts"]["candidate_files"],
                     f'{v["counts"]["correct_files"]} ({v["counts"]["correct_deleted"]} del)',
                     len(c["checks"]["missing_labels"]), c["spec_timing"],
                     "pass" if rel_ok else "fail", v["classification"]))
        print(json.dumps({k: v[k] for k in ("classification", "failed_checks", "manual_review")}))
    export(records, PROJECT / "dataset" / "validation")
    hdr = ("repo", "PR", "candidates", "correct", "missing", "spec timing", "PR link", "class")
    print("\n" + " | ".join(hdr))
    for r in rows:
        print(" | ".join(str(x) for x in r))


if __name__ == "__main__":
    main()
