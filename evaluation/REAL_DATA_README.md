# real_data_sample.json — what it is and its limitations

Built by `build_real_dataset.py` from the actual SpecMine sample
(`SCREM_SPECMINE_ROOT`). **This is a prototype for early
development, not the official frozen split** — that's Student A's
deliverable per the team plan. Switch to their real split once it lands.

## What's in it

100 real specifications, 47 repos. Each example:

| Field | Meaning |
|---|---|
| `spec_id` | unique id (matches SpecMine's `file_url_sha16`) |
| `repo_name` | GitHub repo, e.g. `runtime-env/runtime-env` |
| `spec_tool` | which tool produced the spec (openspec / speckit / etc.) |
| `spec_text` | the real spec Markdown content |
| `candidate_files` | pool of file paths to rank (median 131, range 5–289) |
| `correct_files` | **Labels A** — explicit spec→code references |
| `labels_b_files` | **Labels B** — code files changed in the same PR as this spec (61/100 examples have this; can be empty) |

## Known limitation (real, not a bug)

SpecMine never ships a repo's actual full file tree (`repo_trees.parquet` is
just metadata: file count, fetch status — not a listing). So
`candidate_files` is an **approximation**: the union of files that happen to
appear elsewhere in the sample for that repo (other specs' code references +
PR-changed files). This is almost certainly missing most of each repo's real
file tree. Every `correct_files` entry is guaranteed to be inside
`candidate_files` (checked — 0 violations), but the *distractor* files a
baseline has to rank against are incomplete, which likely makes the task
easier here than on the real full repo.

## Regenerating it

```bash
# Run from the SCREm project root.
export SCREM_SPECMINE_ROOT="$HOME/specmine-official"
source .venv/bin/activate
python3 evaluation/build_real_dataset.py
```
