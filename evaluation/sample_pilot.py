"""Select a reproducible pilot sample of PRs (offline: SpecMine metadata only).

1. Metadata funnel over (spec, merged PR) pairs -- cheap checks that do not
   need GitHub. Counts are reported after every step.
2. Primary specification per PR (one example per PR), chosen by this rule,
   applied in order:
     a. per-change spec (openspec change/archive, speckit feature, ...)
        over a living capability spec (openspec/specs/<capability>/)
     b. more of the spec's change-name tokens found in the PR title + branch
     c. spec path, alphabetically (deterministic tie-break)
   The other specs touched by the PR are kept in other_spec_ids_in_pr.
3. Stratified random sample with a fixed seed. Strata (by the primary spec):
     pre_existing_change_spec  spec modified/renamed by the PR (likely strict)
     added_in_pr               spec added by the PR (likely relaxed)
     living_spec               living spec modified/renamed (likely relaxed)
   At most MAX_PER_REPO PRs per repository in the whole sample.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from specmine_pipeline import (MAX_LABELS, RELEASE_TITLE, LONG_LIVED_BRANCHES, SpecMine,
                               is_living_spec, link_evidence, path_rule)

SEED = 20261011
STRATA_SIZES = {"pre_existing_change_spec": 20, "added_in_pr": 20, "living_spec": 10}
MAX_PER_REPO = 2
OUT = Path(__file__).with_name("pilot_sample.json")


def eligible_prs(sm, verbose=True):
    """Metadata funnel + primary spec per PR + stratum, using the CURRENT rules.
    Returns (primary DataFrame, funnel list)."""
    funnel = []

    def step(name, df):
        funnel.append({"step": name, "pairs": len(df),
                       "prs": int(df[["repo_name", "pr_number"]].drop_duplicates().shape[0]),
                       "repos": int(df.repo_name.nunique())})
        if verbose:
            print(f"{name:<70} pairs={len(df):>6} PRs={funnel[-1]['prs']:>5} repos={funnel[-1]['repos']:>4}")

    pairs = sm.pr_files[sm.pr_files.is_spec == 1].merge(
        sm.spec_files, on=["repo_name", "file_path"])
    pairs = pairs.merge(sm.prs[["repo_name", "pr_number", "is_merged", "merged_at", "title",
                                "head_branch", "base_branch"]], on=["repo_name", "pr_number"])
    step("0. spec touched by a PR", pairs)
    pairs = pairs[pairs.is_merged == 1]
    step("1. PR merged", pairs)

    ev = [link_evidence(p, fb, t, b) for p, fb, t, b in
          zip(pairs.file_path, pairs.feature_branch, pairs.title, pairs.head_branch)]
    pairs = pairs.assign(link_ok=[e["independent_link"] for e in ev],
                         token_frac=[len(e["tokens_in_title_or_branch"]) for e in ev])
    pairs = pairs[pairs.link_ok]
    step("2. independent link (spec name/number/branch in PR title or branch)", pairs)

    release = pairs.title.str.contains(RELEASE_TITLE) | pairs.head_branch.isin(LONG_LIVED_BRANCHES) \
        | pairs.head_branch.str.startswith("release")
    pairs = pairs[~release]
    step("3. not a release/sync PR", pairs)
    pairs = pairs[pairs.base_branch == pairs.repo_default_branch]
    step("4. PR targets the default branch", pairs)

    pf = sm.pr_files
    lab = pf[pf.change_status.isin(["modified", "removed"])
             & pf.file_path.map(lambda p: path_rule(p) is None)]
    n_lab = lab.groupby(["repo_name", "pr_number"]).size().rename("n_labels").reset_index()
    pairs = pairs.merge(n_lab, on=["repo_name", "pr_number"], how="left").fillna({"n_labels": 0})
    pairs = pairs[pairs.n_labels >= 1]
    step("5. >=1 modified/deleted eligible code file", pairs)
    pairs = pairs[pairs.n_labels <= MAX_LABELS]
    step(f"6. <= {MAX_LABELS} labels", pairs)

    pairs = pairs.assign(living=[is_living_spec(p, r) for p, r in zip(pairs.file_path, pairs.spec_role)])
    merged = pf[pf.is_spec == 1].merge(sm.prs[sm.prs.is_merged == 1][["repo_name", "pr_number", "merged_at"]],
                                       on=["repo_name", "pr_number"])
    first_merge = merged.groupby(["repo_name", "file_path"]).merged_at.min().rename("first_merge")
    pairs = pairs.join(first_merge, on=["repo_name", "file_path"])
    pairs = pairs[pairs.living | (pairs.merged_at <= pairs.first_merge)]
    step("7. no earlier merged PR on the same per-change spec", pairs)

    # ---- primary spec per PR ----
    pairs = pairs.sort_values(["repo_name", "pr_number", "living", "token_frac", "file_path"],
                              ascending=[True, True, True, False, True])
    others = pairs.groupby(["repo_name", "pr_number"]).file_url_sha16.apply(list)
    primary = pairs.drop_duplicates(["repo_name", "pr_number"]).copy()
    primary["other_spec_ids"] = [others[(r, n)][1:] for r, n in zip(primary.repo_name, primary.pr_number)]
    step("8. one primary spec per PR", primary)

    def stratum(row):
        if row.living:
            return "living_spec" if row.change_status != "added" else "added_in_pr"
        return "added_in_pr" if row.change_status == "added" else "pre_existing_change_spec"
    primary["stratum"] = primary.apply(stratum, axis=1)
    return primary, funnel


def main():
    # pilot_sample.json was drawn on 2026-10-11 under the ORIGINAL link rule
    # (before the title/branch-only rule). Re-running would draw a different
    # sample, so never overwrite it.
    if OUT.exists():
        sys.exit(f"{OUT} exists; the pilot sample is frozen and will not be overwritten.")
    sm = SpecMine()
    primary, funnel = eligible_prs(sm)
    population = primary.stratum.value_counts().to_dict()
    print("population by stratum:", population)

    # ---- stratified random sample ----
    rng = np.random.default_rng(SEED)
    per_repo, sample = {}, []
    for name, size in STRATA_SIZES.items():
        pool = primary[primary.stratum == name].sort_values(["repo_name", "pr_number"]).reset_index(drop=True)
        taken = 0
        for i in rng.permutation(len(pool)):
            row = pool.iloc[i]
            if taken == size:
                break
            if per_repo.get(row.repo_name, 0) >= MAX_PER_REPO:
                continue
            per_repo[row.repo_name] = per_repo.get(row.repo_name, 0) + 1
            taken += 1
            sample.append({"repo_name": row.repo_name, "pr_number": int(row.pr_number),
                           "spec_id": row.file_url_sha16, "spec_path": row.file_path,
                           "stratum": name, "n_labels_metadata": int(row.n_labels),
                           "other_spec_ids": list(row.other_spec_ids)})

    OUT.write_text(json.dumps({
        "seed": SEED, "strata_sizes": STRATA_SIZES, "max_per_repo": MAX_PER_REPO,
        "population_by_stratum": population, "funnel": funnel, "sample": sample,
    }, indent=2))
    print(f"sampled {len(sample)} PRs from {len(per_repo)} repos -> {OUT}")


if __name__ == "__main__":
    main()
