# real_data_sample_labelB.json — Label B only, what it is and its limits

Built by `build_real_dataset_labelB.py`. Same prototype caveat as the Label A
version: **not Student A's frozen split**, just something to test your
evaluation/baseline code against now.

## What changed from the Label A version

- `correct_files` here = **Label B only** (PR co-change), not Label A.
- **Noise filter applied**: dropped every PR that touched more than 50 code
  files before building anything (checked the real distribution first —
  median PR size is 11 files, 75th percentile 24, so 50 only removes genuine
  outliers, not typical PRs — kept 4,877/5,335 PRs).
- **Diversity fix**: capped at 4 examples per repo, so a few very active
  repos can't dominate the sample (first attempt without this cap only hit
  7 repos total; capped version reaches 59).

## Numbers, so you know what you're actually working with

- 100 examples, 59 distinct repos.
- `correct_files` per spec: min 1, **median 14**, max 75.
- Candidate pool size: min 17, median 138, max 289.
- Sanity check passed: every `correct_files` entry is inside `candidate_files` (0 violations).

## The thing still worth flagging

**Median 14 "correct" files per spec is a lot**, even after the 50-file PR
cutoff. Compare that to Label A, where a spec usually has exactly 1 correct
file. This is the nature of co-change labels: if a PR touches 14-50 files
alongside a spec, ALL of them get counted as "correct" for that spec, even
though realistically only a handful actually implement it — the rest just
happened to be edited in the same commit (refactors, adjacent changes,
etc.). Lowering `MAX_PR_CODE_FILES` further (e.g. to 10 or 20) would tighten
this at the cost of fewer usable examples — worth deciding based on how
precise you need `correct_files` to be for your specific use.

## Regenerating it

```bash
# Run from the SCREm project root.
export SCREM_SPECMINE_ROOT="$HOME/specmine-official"
source .venv/bin/activate
python3 evaluation/build_real_dataset_labelB.py
```
