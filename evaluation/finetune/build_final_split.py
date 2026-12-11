"""Build the final SCREm fine-tuning dataset: one repo-disjoint split.

Sources
    --v2     SCREm v2 folder: strict.jsonl, relaxed.jsonl, splits.json
             (train/val/test; contains the 150 baseline examples)
    --pilot  SCREm_New_Data strict.jsonl (v3 pilot, split=null)
    --v3     SCREm_v3 folder: strict.jsonl, relaxed.jsonl (v3 main, split=null)

Rules
    * Every v2 repo keeps its v2 split. Test is exactly v2's test.
    * New repos (pilot + v3) never go to test (data-team request).
    * Val is enlarged: new repos with 2..5 strict examples are shuffled with a
      fixed seed and moved to val until val gains >= VAL_TARGET strict
      examples. The cap keeps any single new repo from dominating val.
    * All other new repos go to train.
    * Val/test use strict examples only; relaxed examples of val/test repos
      are kept in the files but never used (data.py only trains on relaxed
      examples from train repos), exactly as in v2.

Output (--out): strict.jsonl, relaxed.jsonl, splits.json, README.md.
Each record's `split` field is set to its repo's split. Nothing else in the
records is changed.

    python evaluation/finetune/build_final_split.py \
        --v2 ~/Downloads/"dataset 2" --pilot ~/Downloads/SCREm_New_Data/strict.jsonl \
        --v3 SCREm_v3 --out kaggle_upload/screm-data-final
"""

import argparse
import collections
import json
import random
from pathlib import Path

SEED = 20261117
VAL_TARGET = 250
VAL_REPO_MIN, VAL_REPO_MAX = 2, 5


def iter_jsonl(path: Path):
    with open(path) as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", type=Path, required=True)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--v3", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    v2_split = json.loads((args.v2 / "splits.json").read_text())["assignment"]
    strict_src = [args.v2 / "strict.jsonl", args.pilot, args.v3 / "strict.jsonl"]
    relaxed_src = [args.v2 / "relaxed.jsonl", args.v3 / "relaxed.jsonl"]

    # Pass 1: strict counts per new repo.
    new_strict = collections.Counter()
    new_repos = set()
    for src in strict_src + relaxed_src:
        for r in iter_jsonl(src):
            if r["repo_name"] not in v2_split:
                new_repos.add(r["repo_name"])
                if r["classification"] == "strict":
                    new_strict[r["repo_name"]] += 1
    v2_lower = {r.lower() for r in v2_split}
    clash = sorted(r for r in new_repos if r.lower() in v2_lower)
    if clash:
        raise ValueError(f"new repos differ from v2 repos only by case: {clash}")

    # Seeded val selection among new repos with 2..5 strict examples.
    pool = sorted(r for r, n in new_strict.items() if VAL_REPO_MIN <= n <= VAL_REPO_MAX)
    random.Random(SEED).shuffle(pool)
    val_new, added = [], 0
    for repo in pool:
        if added >= VAL_TARGET:
            break
        val_new.append(repo)
        added += new_strict[repo]

    assignment = dict(v2_split)
    for repo in sorted(new_repos):
        assignment[repo] = "val" if repo in set(val_new) else "train"

    # Pass 2: write merged files with the split field set.
    args.out.mkdir(parents=True, exist_ok=True)
    counts = collections.Counter()
    seen = set()
    for name, sources in (("strict.jsonl", strict_src), ("relaxed.jsonl", relaxed_src)):
        with open(args.out / name, "w") as out:
            for src in sources:
                for r in iter_jsonl(src):
                    if r["spec_id"] in seen:
                        raise ValueError(f"duplicate spec_id {r['spec_id']}")
                    seen.add(r["spec_id"])
                    split = assignment[r["repo_name"]]
                    if r.get("split") not in (None, split):
                        raise ValueError(f"{r['spec_id']}: split {r['split']} != {split}")
                    r["split"] = split
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
                    counts[(name.split(".")[0], split)] += 1

    repos_per_split = collections.Counter(assignment.values())
    (args.out / "splits.json").write_text(json.dumps({
        "method": ("SCREm final fine-tuning split: v2 repo assignment unchanged (test = v2 test); "
                   f"new v3 repos with {VAL_REPO_MIN}-{VAL_REPO_MAX} strict examples shuffled "
                   f"(seed {SEED}) into val until +{VAL_TARGET} strict; all other new repos train"),
        "seed": SEED,
        "val_repos_added": sorted(val_new),
        "counts": {f"{c}_{s}": n for (c, s), n in sorted(counts.items())},
        "repositories": dict(repos_per_split),
        "assignment": dict(sorted(assignment.items())),
    }, indent=1))

    s = {k: counts[("strict", k)] for k in ("train", "val", "test")}
    rl = {k: counts[("relaxed", k)] for k in ("train", "val", "test")}
    (args.out / "README.md").write_text(f"""# screm-data-final

One repository-disjoint split for fine-tuning, built by
`evaluation/finetune/build_final_split.py` (seed {SEED}).

| Split | Strict | Relaxed in file | Repos |
|---|---|---|---|
| train | {s['train']} | {rl['train']} (used for training) | {repos_per_split['train']} |
| val | {s['val']} | {rl['val']} (not used) | {repos_per_split['val']} |
| test | {s['test']} | {rl['test']} (not used) | {repos_per_split['test']} |

* Sources: SCREm v2, v3 pilot (SCREm_New_Data) and v3 main (SCREm_v3_Main_Ishrat).
* Test = v2 test, unchanged (contains the 37 baseline test examples).
* Val = v2 val + {len(val_new)} new repos ({added} strict examples, at most
  {VAL_REPO_MAX} per repo), so val is no longer dominated by one repository.
* All other new repos are train. New data never enters test (data-team request).
* Code-store blobs are not included (path-only task).
""")
    print(json.dumps({"strict": s, "relaxed": rl, "repos": dict(repos_per_split),
                      "val_repos_added": len(val_new), "val_strict_added": added}, indent=1))


if __name__ == "__main__":
    main()
