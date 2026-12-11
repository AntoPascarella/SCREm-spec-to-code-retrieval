"""Draw the reproducible 450-PR expansion sample (offline, SpecMine metadata only).

Frame   : all PRs passing the CURRENT metadata funnel (sample_pilot.eligible_prs:
          title/branch link rule, not release/sync, default branch, 1..30
          eligible modified/deleted code files, no earlier merged PR on the
          same per-change spec), one primary spec per PR.
Excluded: the 50 pilot PRs (no duplicates).
Strata  : the pilot's metadata categories (pre_existing_change_spec,
          added_in_pr, living_spec). Within each stratum PRs are drawn
          uniformly at random with a fixed seed. With MAX_PER_REPO set, at most
          that many PRs are taken per (stratum, repository) cell so a few very
          active repositories cannot dominate; each sampled PR records its
          cell size (available / taken) so acceptance rates are re-weighted
          (post-stratification) and remain unbiased for the population.
          Strict-likely PRs are oversampled on purpose (strict is scarce).

Usage: python evaluation/sample_expanded.py [--max-per-repo N]
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample_pilot import eligible_prs
from specmine_pipeline import SpecMine

SEED = 20261014
# Target sizes; a stratum that cannot fill its target under the cap passes the
# remainder to added_in_pr (the only stratum large enough to absorb it).
STRATA_SIZES = {"pre_existing_change_spec": 220, "added_in_pr": 190, "living_spec": 40}
TOTAL = sum(STRATA_SIZES.values())
PILOT = Path(__file__).with_name("pilot_sample.json")
OUT = Path(__file__).with_name("expanded_sample.json")


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists; the expansion sample is frozen and will not be overwritten.")
    sm = SpecMine()
    primary, funnel = eligible_prs(sm)
    pilot = {(x["repo_name"], x["pr_number"]) for x in json.loads(PILOT.read_text())["sample"]}
    in_frame = [(r, n) in pilot for r, n in zip(primary.repo_name, primary.pr_number)]
    population = primary.stratum.value_counts().to_dict()
    pool_all = primary[[not x for x in in_frame]]

    cap = int(sys.argv[sys.argv.index("--max-per-repo") + 1]) if "--max-per-repo" in sys.argv else None
    rng = np.random.default_rng(SEED)
    sample, sizes = [], dict(STRATA_SIZES)
    for name in ("pre_existing_change_spec", "living_spec", "added_in_pr"):
        if name == "added_in_pr":
            sizes[name] = TOTAL - len(sample)
        pool = pool_all[pool_all.stratum == name].sort_values(["repo_name", "pr_number"]).reset_index(drop=True)
        taken, per_repo = [], {}
        for i in rng.permutation(len(pool)):
            if len(taken) == sizes[name]:
                break
            repo = pool.repo_name[i]
            if cap is not None and per_repo.get(repo, 0) >= cap:
                continue
            per_repo[repo] = per_repo.get(repo, 0) + 1
            taken.append(i)
        sizes[name] = len(taken)
        available = pool.repo_name.value_counts().to_dict()
        for i in sorted(taken):
            row = pool.iloc[i]
            sample.append({"repo_name": row.repo_name, "pr_number": int(row.pr_number),
                           "spec_id": row.file_url_sha16, "spec_path": row.file_path,
                           "stratum": name, "n_labels_metadata": int(row.n_labels),
                           "other_spec_ids": list(row.other_spec_ids),
                           "cell_available": int(available[row.repo_name]),
                           "cell_taken": per_repo[row.repo_name]})
    keys = [(x["repo_name"], x["pr_number"]) for x in sample]
    assert len(keys) == len(set(keys)) and not set(keys) & pilot, "duplicate PRs"
    OUT.write_text(json.dumps({
        "seed": SEED, "strata_sizes": sizes, "max_per_repo_per_stratum": cap,
        "population_by_stratum": population,
        "pilot_prs_in_frame": int(sum(in_frame)),
        "available_after_excluding_pilot": pool_all.stratum.value_counts().to_dict(),
        "funnel": funnel, "sample": sample,
    }, indent=2))
    print(f"sampled {len(sample)} PRs from {len({x['repo_name'] for x in sample})} repos -> {OUT}")


if __name__ == "__main__":
    main()
