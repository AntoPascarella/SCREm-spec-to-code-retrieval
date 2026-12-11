"""Dataset path configuration for the SCREm spec-to-code project.

All scripts import dataset paths from here rather than hardcoding them.
Set the environment variable SCREM_DATASET_ROOT to point to your local
UB Box download after downloading the dataset:

    export SCREM_DATASET_ROOT=/path/to/ubbox/download

If not set, defaults to a `dataset/` folder in the repository root
(the original development layout).
"""

import os
from pathlib import Path

# Repository root (parent of evaluation/)
_REPO_ROOT = Path(__file__).resolve().parent.parent

# Dataset root: override with SCREM_DATASET_ROOT env var
_env = os.environ.get("SCREM_DATASET_ROOT")
DATASET_ROOT = Path(_env).expanduser() if _env else (_REPO_ROOT / "dataset")

# Upstream SpecMine sample, separate from the derived SCREm dataset.
SPECMINE_DIR = Path(os.environ.get("SCREM_SPECMINE_ROOT") or
                    (_REPO_ROOT / "specmine-official")).expanduser()

# Sub-directories
SPECMINE_SPEC_DIR = DATASET_ROOT / "specmine_spec"
EXPANDED_500_DIR  = DATASET_ROOT / "expanded_500"
PILOT_DIR         = DATASET_ROOT / "pilot"

# Convenience paths for the most-used files
SPECMINE_SPEC_STRICT  = SPECMINE_SPEC_DIR / "strict.jsonl"
SPECMINE_SPEC_RELAXED = SPECMINE_SPEC_DIR / "relaxed.jsonl"
SPECMINE_SPEC_SPLITS  = SPECMINE_SPEC_DIR / "splits.json"

EXPANDED_STRICT  = EXPANDED_500_DIR / "strict.jsonl"
EXPANDED_RELAXED = EXPANDED_500_DIR / "relaxed.jsonl"
EXPANDED_BLOBS   = EXPANDED_500_DIR / "code_store" / "blobs.sqlite"

PILOT_STRICT  = PILOT_DIR / "strict.jsonl"
PILOT_RELAXED = PILOT_DIR / "relaxed.jsonl"
PILOT_BLOBS   = PILOT_DIR / "code_store" / "blobs.sqlite"


def check_dataset(require_blobs: bool = False) -> None:
    """Raise a clear error if expected dataset files are missing."""
    missing = []
    for p in [SPECMINE_SPEC_STRICT, SPECMINE_SPEC_RELAXED,
              EXPANDED_STRICT, EXPANDED_RELAXED]:
        if not p.exists():
            missing.append(str(p))
    if require_blobs and not EXPANDED_BLOBS.exists():
        missing.append(str(EXPANDED_BLOBS))
    if missing:
        raise FileNotFoundError(
            f"Dataset files not found:\n" +
            "\n".join(f"  {p}" for p in missing) +
            f"\n\nSet SCREM_DATASET_ROOT to your UB Box download location:\n"
            f"  export SCREM_DATASET_ROOT=/path/to/ubbox/download\n"
            f"  (current value: {DATASET_ROOT})"
        )


def check_specmine() -> None:
    """Validate the upstream files required by the collection pipeline."""
    required = ["data/spec_files.parquet", "data/pull_requests.parquet",
                "data/pr_files.parquet", "data/spec_links.parquet", "specs.jsonl.gz"]
    missing = [str(SPECMINE_DIR / name) for name in required
               if not (SPECMINE_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "SpecMine source files not found:\n" + "\n".join(missing) +
            "\nClone https://github.com/shyamagarwal13/specmine-official "
            "and set SCREM_SPECMINE_ROOT to its root directory."
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check SCREm input paths.")
    parser.add_argument("--source", choices=["dataset", "specmine"], required=True)
    args = parser.parse_args()
    if args.source == "specmine":
        check_specmine()
        print(f"SpecMine inputs found: {SPECMINE_DIR}")
    else:
        check_dataset()
        print(f"SCREm dataset found: {DATASET_ROOT}")
