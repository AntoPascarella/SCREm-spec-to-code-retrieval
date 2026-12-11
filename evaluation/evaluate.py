"""
evaluate.py - shared evaluation script for spec-to-code retrieval.

This file has two clearly separate parts, on purpose:

  1. DATA LOADING  - reads examples from a JSON file into plain Python
     lists/dicts. This is the ONLY part that knows about JSON or file paths.

  2. METRIC FUNCTIONS - take plain Python lists (a ranked list of files, and
     a set of correct files) and return a number. These functions do NOT
     know where the data came from.

Why split it this way? Right now the data comes from toy_data.json. Later,
Student A will give us the real SpecMine-based data in a different format.
When that happens, we only need to write a NEW loading function - the metric
functions below (recall_at_k, reciprocal_rank, etc.) will not need to change
at all, because they never depended on JSON in the first place.

-------------------------------------------------------------------
EXACT METRIC DEFINITIONS USED IN THIS FILE (read this before using it)
-------------------------------------------------------------------

For one specification, we are given:
  - a RANKED list of candidate files (the retrieval system's guess, best
    file first, e.g. candidate_files[0] is what the system thinks is the
    single most likely file).
  - a SET of correct files (the ground truth - the file or files that
    actually implement the specification). There can be ONE or MULTIPLE
    correct files for the same specification.

Reciprocal Rank (RR) for one specification:
  - Look through the ranked list from the top (rank 1) downward.
  - Find the FIRST file that is in the correct-files set.
  - RR = 1 / (rank of that first correct file).
  - If no correct file appears anywhere in the ranked list, RR = 0.
  - Example: if the first correct file is at rank 3, RR = 1/3 = 0.333...

MRR (Mean Reciprocal Rank) across multiple specifications:
  - Just the average (mean) of the RR values, one per specification.

Recall@K for one specification (this is the definition we use - see note
below, since there is more than one common definition in the literature):
  - Look at only the TOP K files in the ranked list (the first K entries).
  - Count how many of the correct files appear in those top K files.
  - Recall@K = (number of correct files found in top K) / (total number of
    correct files for this specification).
  - This means Recall@K is a FRACTION between 0.0 and 1.0, and it correctly
    handles specifications with MULTIPLE correct files: if a specification
    has 2 correct files and only 1 of them shows up in the top K, Recall@K
    for that specification is 0.5, not 1.0.
  - (Note: some papers instead define Recall@K as simply "1 if ANY correct
    file is in the top K, else 0" - sometimes called "Hit@K" or "Success@K".
    That definition ignores how many correct files exist. We are NOT using
    that definition here, because the assignment specifically asks us to
    correctly support multiple correct files per specification, and the
    fraction-based definition above is the one that actually changes its
    answer when there are multiple correct files.)

Recall@K across multiple specifications:
  - The average (mean) of the per-specification Recall@K values.
"""

import json
import os


# =====================================================================
# PART 1: DATA LOADING
# (This is the only part of the file that knows about JSON/file paths.)
# =====================================================================

def load_toy_data(filename="toy_data.json"):
    """
    Load the toy dataset from a JSON file and return it as a plain Python
    list of dictionaries. Each dictionary looks like:

        {
            "spec_id": "spec_001_login",
            "spec_text": "...",
            "candidate_files": ["fileA.py", "fileB.py", ...],   # ranked
            "correct_files": ["fileA.py"]                        # ground truth
        }

    We build the full path using this file's own location (not the
    "current directory" you happen to run Python from) so that the script
    works correctly no matter where you run it from.
    """
    # os.path.dirname(__file__) = the folder this evaluate.py file lives in.
    this_folder = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(this_folder, filename)

    with open(full_path, "r") as f:
        data = json.load(f)  # json.load turns the JSON text into Python lists/dicts

    return data


# =====================================================================
# PART 2: METRIC FUNCTIONS (pure Python - no file/JSON knowledge at all)
# =====================================================================

def reciprocal_rank(ranked_files, correct_files):
    """
    Compute the Reciprocal Rank for ONE specification.

    ranked_files:  a list of file names, ordered best-guess-first.
                   Example: ["auth/login_handler.py", "auth/session.py"]
    correct_files: a list (or set) of the file names that are actually
                   correct for this specification.

    Returns a float between 0.0 and 1.0.
    """
    # Using a set makes the "is this file correct?" check fast, and also
    # means we don't care if correct_files was given as a list or a set.
    correct_set = set(correct_files)

    # enumerate(ranked_files, start=1) gives us (rank, file_name) pairs,
    # where rank starts counting at 1 (not 0), matching how humans count
    # "rank 1, rank 2, rank 3...".
    for rank, file_name in enumerate(ranked_files, start=1):
        if file_name in correct_set:
            # We found the FIRST correct file - stop immediately and return.
            return 1.0 / rank

    # We looked through the entire ranked list and found no correct file.
    return 0.0


def recall_at_k(ranked_files, correct_files, k):
    """
    Compute Recall@K for ONE specification, using the fraction-based
    definition explained at the top of this file.

    ranked_files:  ranked list of file names (best guess first).
    correct_files: list/set of correct file names for this specification.
    k:             how many top-ranked files to look at (e.g. 1, 5, or 10).
    """
    correct_set = set(correct_files)

    # Guard against a specification with zero correct files, so we never
    # divide by zero. This should not normally happen in real data.
    if len(correct_set) == 0:
        return 0.0

    # ranked_files[:k] takes just the first k entries of the list. If the
    # list is shorter than k, Python simply gives back the whole list - it
    # will not crash, which is exactly the behavior we want.
    top_k_files = ranked_files[:k]

    # Count how many of the top-k files are also in the correct-files set.
    num_correct_in_top_k = 0
    for file_name in top_k_files:
        if file_name in correct_set:
            num_correct_in_top_k += 1

    return num_correct_in_top_k / len(correct_set)


def mean_reciprocal_rank(examples):
    """
    Compute MRR across a LIST of specifications.

    examples: a list of dicts, each with "candidate_files" and
              "correct_files" keys (this is exactly the format that
              load_toy_data() returns).
    """
    all_rr_scores = []
    for example in examples:
        rr = reciprocal_rank(example["candidate_files"], example["correct_files"])
        all_rr_scores.append(rr)

    # sum(...) / len(...) is just "the average" (mean).
    return sum(all_rr_scores) / len(all_rr_scores)


def mean_recall_at_k(examples, k):
    """
    Compute the average Recall@K across a LIST of specifications.
    Same idea as mean_reciprocal_rank, but for Recall@K.
    """
    all_recall_scores = []
    for example in examples:
        r = recall_at_k(example["candidate_files"], example["correct_files"], k)
        all_recall_scores.append(r)

    return sum(all_recall_scores) / len(all_recall_scores)


# =====================================================================
# PART 3: MAIN PROGRAM
# (Runs when you execute "python3 evaluate.py" directly.)
# =====================================================================

def main():
    examples = load_toy_data("toy_data.json")

    mrr = mean_reciprocal_rank(examples)
    recall_1 = mean_recall_at_k(examples, k=1)
    recall_5 = mean_recall_at_k(examples, k=5)
    recall_10 = mean_recall_at_k(examples, k=10)

    result_lines = [
        f"Evaluated {len(examples)} specifications from toy_data.json",
        f"MRR = {mrr:.4f}",
        f"Recall@1 = {recall_1:.4f}",
        f"Recall@5 = {recall_5:.4f}",
        f"Recall@10 = {recall_10:.4f}",
    ]

    # Print to the terminal so you see it immediately.
    for line in result_lines:
        print(line)

    # Also save the same result to results/toy_results.txt, so there is a
    # permanent record of this run that you (or Student C later) can look
    # back at without having to re-run the script.
    this_folder = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(this_folder)
    results_path = os.path.join(project_root, "results", "toy_results.txt")

    with open(results_path, "w") as f:
        f.write("\n".join(result_lines) + "\n")

    print(f"\nResults also saved to: {results_path}")


# This is a common Python pattern: the code inside this "if" only runs when
# you execute this file directly (python3 evaluate.py). It does NOT run if
# another file imports evaluate.py (like test_evaluate.py does), which lets
# test_evaluate.py safely reuse the functions above without also re-running
# main() every time.
if __name__ == "__main__":
    main()
