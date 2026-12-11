"""Data loading for Jina fine-tuning on the spec -> file-path retrieval task.

Dataset layout (SCREM_DATASET_ROOT, default: <repo>/dataset):
    strict.jsonl   relaxed.jsonl   splits.json

This is the final split built by build_final_split.py from SCREm v2, the v3
pilot and the v3 main collection:
    train  1692 strict + relaxed examples of train repos
    val     462 strict (v2 val + 250 from 84 new repos, max 5 per repo)
    test    174 strict (= v2 test, unchanged)
Repos never cross splits. The 50 repos of the published baselines keep their
baseline splits; this is checked against evaluation/baselines/strict_splits.json.

Splits returned by load_all():
    train, val, test      strict examples (val/test are what we score on)
    relaxed_train         relaxed examples from train repos (training only)
    val_base, test_base   the baseline's 38 val / 37 test examples, so results
                          stay comparable with evaluation/baselines/summary.json

Training examples where every candidate is a correct file have nothing to
rank and are dropped. Dataset files are never modified.
"""

import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent
KAGGLE_INPUT = Path("/kaggle/input")


def _find_dataset_root() -> Path:
    """SCREM_DATASET_ROOT if set; else <repo>/dataset; else search /kaggle/input."""
    if os.environ.get("SCREM_DATASET_ROOT"):
        return Path(os.environ["SCREM_DATASET_ROOT"]).expanduser()
    local = PROJECT / "dataset"
    if (local / "strict.jsonl").exists() or not KAGGLE_INPUT.exists():
        return local
    hits = sorted(p.parent for p in KAGGLE_INPUT.rglob("strict.jsonl")
                  if (p.parent / "splits.json").exists())
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise FileNotFoundError(f"Several datasets under {KAGGLE_INPUT}: {hits}. "
                                "Set SCREM_DATASET_ROOT to the one to use.")
    return local


DATASET_ROOT = _find_dataset_root()
BASELINE_SPLITS = PROJECT / "evaluation" / "baselines" / "strict_splits.json"
BASELINE_IDS = HERE / "baseline150_spec_ids.json"


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_all() -> dict[str, list[dict]]:
    """All splits (see module docstring). Fails loudly on any leakage."""
    if not (DATASET_ROOT / "strict.jsonl").exists():
        raise FileNotFoundError(
            f"No strict.jsonl in {DATASET_ROOT}. "
            "Set SCREM_DATASET_ROOT to the folder that contains strict.jsonl.")
    split_of = json.loads((DATASET_ROOT / "splits.json").read_text())["assignment"]

    # The split must keep every baseline repo where the baseline put it.
    old = json.loads(BASELINE_SPLITS.read_text())["assignment"]
    moved = {r: (s, split_of.get(r)) for r, s in old.items() if split_of.get(r) != s}
    if moved:
        raise ValueError(f"baseline repos changed split: {moved}")

    data = {"train": [], "val": [], "test": []}
    for r in _read_jsonl(DATASET_ROOT / "strict.jsonl"):
        data[split_of[r["repo_name"]]].append(r)
    data["relaxed_train"] = [r for r in _read_jsonl(DATASET_ROOT / "relaxed.jsonl")
                             if split_of[r["repo_name"]] == "train"]
    for key in ("train", "relaxed_train"):
        data[key] = [r for r in data[key] if has_negatives(r)]

    base = {k: set(v) for k, v in json.loads(BASELINE_IDS.read_text())["splits"].items()}
    data["val_base"] = [r for r in data["val"] if r["spec_id"] in base["val"]]
    data["test_base"] = [r for r in data["test"] if r["spec_id"] in base["test"]]
    if (len(data["val_base"]), len(data["test_base"])) != (len(base["val"]), len(base["test"])):
        raise ValueError("baseline val/test examples missing from this dataset")

    check_no_leakage(data)
    return data


def check_no_leakage(data: dict[str, list[dict]]) -> None:
    def repos(*keys):
        return {r["repo_name"].lower() for k in keys for r in data[k]}

    train, val, test = repos("train", "relaxed_train"), repos("val"), repos("test")
    for a, b, name in [(train, val, "train/val"), (train, test, "train/test"),
                       (val, test, "val/test")]:
        if a & b:
            raise ValueError(f"repo leakage {name}: {sorted(a & b)}")
    ids = [r["spec_id"] for k in ("train", "val", "test", "relaxed_train") for r in data[k]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate spec_id across splits")


def has_negatives(record: dict) -> bool:
    """False if every candidate is a correct file (nothing to rank)."""
    return len(correct_indices(record)) < len(record["candidate_files"])


def correct_indices(record: dict) -> set[int]:
    """Indices into candidate_files that are correct answers."""
    correct = {f["path"] for f in record["correct_files"]}
    return {i for i, c in enumerate(record["candidate_files"]) if c["path"] in correct}


if __name__ == "__main__":
    print(f"dataset: {DATASET_ROOT}")
    d = load_all()
    for k, v in d.items():
        print(f"{k:14s} {len(v):5d} examples, {len({r['repo_name'] for r in v})} repos")
    print("leakage check: OK")
