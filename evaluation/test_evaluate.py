"""
test_evaluate.py - hand-checkable tests for the metric functions in evaluate.py.

These tests use TINY, made-up file lists like ["A", "B", "C"] instead of the
real toy_data.json examples. That is on purpose: with only 3-5 short file
names, you can work out the expected answer yourself with pencil and paper
(or a calculator) and then confirm the code agrees with you. That is exactly
what "manually verifiable" means.

How to run this file:
    python3 test_evaluate.py

If every test passes, you will see something like "OK" at the bottom with no
errors. If a test fails, Python will print exactly which test failed and
what value it expected vs. what it actually got.
"""

import unittest

# Because this file sits in the same folder as evaluate.py, Python can find
# it directly with a simple import - no extra setup needed.
from evaluate import reciprocal_rank, recall_at_k, mean_reciprocal_rank, mean_recall_at_k


class TestReciprocalRank(unittest.TestCase):
    """Tests for the reciprocal_rank() function, one specification at a time."""

    def test_correct_file_at_rank_1(self):
        # The correct file "A" is the very first (best-ranked) file.
        ranked = ["A", "B", "C"]
        correct = {"A"}
        # By hand: first correct file found is at rank 1, so RR = 1/1 = 1.0
        self.assertEqual(reciprocal_rank(ranked, correct), 1.0)

    def test_correct_file_at_rank_3(self):
        # The correct file "A" shows up third in the ranked list.
        ranked = ["X", "Y", "A", "B"]
        correct = {"A"}
        # By hand: first correct file found is at rank 3, so RR = 1/3
        self.assertAlmostEqual(reciprocal_rank(ranked, correct), 1.0 / 3.0)

    def test_correct_file_outside_top_10(self):
        # Build a ranked list of 12 files: "F1", "F2", ..., "F12".
        ranked = [f"F{i}" for i in range(1, 13)]
        # The correct file is F12, which sits at rank 12 (outside top 10).
        correct = {"F12"}
        # RR still looks through the WHOLE ranked list, not just the top 10,
        # so it should find F12 at rank 12: RR = 1/12
        self.assertAlmostEqual(reciprocal_rank(ranked, correct), 1.0 / 12.0)

    def test_multiple_correct_files(self):
        # Two correct files: "B" (rank 2) and "D" (rank 4).
        ranked = ["A", "B", "C", "D", "E"]
        correct = {"B", "D"}
        # RR only cares about the FIRST correct file found, which is "B" at
        # rank 2, so RR = 1/2 = 0.5 (the second correct file, "D", does not
        # matter for reciprocal rank).
        self.assertEqual(reciprocal_rank(ranked, correct), 0.5)

    def test_no_correct_file_retrieved(self):
        # None of the correct files appear anywhere in the ranked list.
        ranked = ["A", "B", "C"]
        correct = {"Z"}
        # By definition, RR = 0.0 when nothing correct was found at all.
        self.assertEqual(reciprocal_rank(ranked, correct), 0.0)


class TestRecallAtK(unittest.TestCase):
    """Tests for the recall_at_k() function, one specification at a time."""

    def test_correct_file_at_rank_1(self):
        ranked = ["A", "B", "C"]
        correct = {"A"}
        # "A" is in the top 1, top 5, and top 10 -> full credit every time.
        self.assertEqual(recall_at_k(ranked, correct, k=1), 1.0)
        self.assertEqual(recall_at_k(ranked, correct, k=5), 1.0)
        self.assertEqual(recall_at_k(ranked, correct, k=10), 1.0)

    def test_correct_file_at_rank_3(self):
        ranked = ["X", "Y", "A", "B"]
        correct = {"A"}
        # Top 1 = ["X"]                -> "A" not there -> Recall@1 = 0/1 = 0.0
        # Top 5 = ["X","Y","A","B"]    -> "A" is there  -> Recall@5 = 1/1 = 1.0
        self.assertEqual(recall_at_k(ranked, correct, k=1), 0.0)
        self.assertEqual(recall_at_k(ranked, correct, k=5), 1.0)
        self.assertEqual(recall_at_k(ranked, correct, k=10), 1.0)

    def test_correct_file_outside_top_10(self):
        ranked = [f"F{i}" for i in range(1, 13)]  # F1..F12
        correct = {"F12"}
        # F12 is rank 12, so it is NOT in the top 1, top 5, or top 10 slice.
        self.assertEqual(recall_at_k(ranked, correct, k=1), 0.0)
        self.assertEqual(recall_at_k(ranked, correct, k=5), 0.0)
        self.assertEqual(recall_at_k(ranked, correct, k=10), 0.0)

    def test_multiple_correct_files(self):
        ranked = ["A", "B", "C", "D", "E"]
        correct = {"B", "D"}  # 2 correct files total
        # Top 1 = ["A"]                    -> 0 of 2 correct found -> 0/2 = 0.0
        # Top 5 = ["A","B","C","D","E"]    -> both "B" and "D" found -> 2/2 = 1.0
        self.assertEqual(recall_at_k(ranked, correct, k=1), 0.0)
        self.assertEqual(recall_at_k(ranked, correct, k=5), 1.0)
        # This is the case that a "hit or no hit" definition would get wrong
        # if only one of the two had been found - see the docstring at the
        # top of evaluate.py for why we use the fraction-based definition.

    def test_no_correct_file_retrieved(self):
        ranked = ["A", "B", "C"]
        correct = {"Z"}
        self.assertEqual(recall_at_k(ranked, correct, k=1), 0.0)
        self.assertEqual(recall_at_k(ranked, correct, k=5), 0.0)
        self.assertEqual(recall_at_k(ranked, correct, k=10), 0.0)


class TestAggregateFunctions(unittest.TestCase):
    """
    Tests for mean_reciprocal_rank() and mean_recall_at_k(), which average
    a metric across SEVERAL specifications at once (this is what the real
    evaluate.py main() function uses on toy_data.json).
    """

    def setUp(self):
        # A tiny made-up "dataset" of 2 specifications, small enough to
        # compute the expected MRR and Recall@K by hand.
        self.examples = [
            {
                "candidate_files": ["A", "B", "C"],
                "correct_files": ["A"],  # correct at rank 1 -> RR = 1.0
            },
            {
                "candidate_files": ["X", "Y", "A", "B"],
                "correct_files": ["A"],  # correct at rank 3 -> RR = 1/3
            },
        ]

    def test_mean_reciprocal_rank(self):
        # By hand: MRR = (1.0 + 1/3) / 2 = (4/3) / 2 = 2/3
        expected = (1.0 + (1.0 / 3.0)) / 2.0
        self.assertAlmostEqual(mean_reciprocal_rank(self.examples), expected)

    def test_mean_recall_at_1(self):
        # Example 1: Recall@1 = 1.0 ("A" is rank 1)
        # Example 2: Recall@1 = 0.0 ("A" is rank 3, not in top 1)
        # Average = (1.0 + 0.0) / 2 = 0.5
        self.assertEqual(mean_recall_at_k(self.examples, k=1), 0.5)

    def test_mean_recall_at_5(self):
        # Example 1: Recall@5 = 1.0
        # Example 2: Recall@5 = 1.0 (rank 3 is within top 5)
        # Average = 1.0
        self.assertEqual(mean_recall_at_k(self.examples, k=5), 1.0)


if __name__ == "__main__":
    unittest.main()
