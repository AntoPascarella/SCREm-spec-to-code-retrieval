# SCREm dataset format

The dataset itself is not included in this repository (it contains specification texts from many third-party repositories under different licenses). This page documents its format so the code can be read and the data rebuilt with [`DATA_COLLECTION_GUIDE.md`](DATA_COLLECTION_GUIDE.md).

## Files

| File | Content |
|---|---|
| `strict.jsonl` | strict examples, one JSON object per line (used for train, val and test) |
| `relaxed.jsonl` | relaxed examples (used for training only) |
| `splits.json` | repository → split assignment (`train` / `val` / `test`); repositories never cross splits |

## Task

- **Query:** `spec_text`, the specification text.
- **Candidates:** `candidate_files`, every eligible code file in the repository at the pull request's merge-base. Spec directories, docs, vendored, generated and non-code files are excluded.
- **Relevant files:** `correct_files`, the candidates that the implementing pull request modified or deleted. Files the PR added cannot be relevant, because they did not exist yet.
- **Representation:** each candidate is represented by `path_text`, its path split into words.

## Strict and relaxed

Both come from the same pull requests and the same pipeline. They differ in when the spec text existed relative to the code.

- **Strict:** the spec text existed *before any implementation code was written* (read at the parent of the PR's first code commit), so it cannot describe code written afterwards.
- **Relaxed:** the spec was written together with or after the code, so its text may reflect the implementation. These examples are easier and are used for training only.

## Record fields

| Field | Meaning |
|---|---|
| `example_id` | `<repo>#<pr>:<spec_id>`, unique |
| `spec_id` | SpecMine's identifier for the spec file |
| `repo_name` | `owner/name` |
| `spec_path`, `spec_pre_change_path` | spec path at the PR head and at the merge-base |
| `spec_text` | the query text |
| `spec_text_source` | `<commit>:<path>` the text was read from |
| `spec_timing` | when the spec text existed relative to the code (for example `added_in_pr_before_code`, `existed_before_pr`, `added_in_same_commit_as_code`) |
| `classification` | `strict` or `relaxed` |
| `split` | `train` / `val` / `test` |
| `primary_pr` | `pr_number`, `pr_title`, `pre_change_commit`, `pr_head_commit`, … |
| `sibling_prs` | other merged PRs touching the same spec, with verification status and contributed labels |
| `candidate_files[]` | `path`, `path_text`, `is_test`, `blob_sha` |
| `correct_files[]` | `path`, `status` (`modified` / `deleted`), `is_test`, `source_pr` |
| `fingerprint` | hash of the candidate and label sets, used for de-duplication |
| `integrity_ok`, `integrity_errors` | build-time checks |

## Final split used for fine-tuning

Built by [`evaluation/finetune/build_final_split.py`](../evaluation/finetune/build_final_split.py) (seed 20261117):

| Split | Strict | Relaxed | Repos with strict |
|---|---:|---:|---:|
| train | 1,692 | 3,028 | 389 |
| val | 462 | not used | 100 |
| test | 174 | not used | 71 |
