import unittest
from unittest.mock import patch

from reviewer import ReviewWorker


class ReviewerSpellingTests(unittest.TestCase):
    def test_review_includes_spelling_and_filters_nonverbatim_suggestions(self):
        worker = ReviewWorker("זה נכרי")
        results = []
        failures = []
        worker.finished_ok.connect(results.append)
        worker.failed.connect(failures.append)
        response = (
            '[{"original":"נכרי","suggested":"נוכרי","reason":"spelling","category":"spelling"},'
            '{"original":"not in source","suggested":"invented","reason":"typo","category":"typo"}]'
        )
        with (
            patch("reviewer.list_corrections", return_value=[{"right_form": "נכרי"}]),
            patch("reviewer.list_glossary", return_value=[]),
            patch("reviewer.list_roshei_teivos", return_value=[]),
            patch("reviewer.generate_text", return_value=response) as generate,
        ):
            worker.run()

        self.assertFalse(failures)
        self.assertEqual(len(results[0]), 1)
        self.assertEqual(results[0][0]["category"], "spelling")
        self.assertIn("spelling", generate.call_args.kwargs["system_instruction"].lower())
        self.assertIn("נכרי", generate.call_args.kwargs["system_instruction"])


if __name__ == "__main__":
    unittest.main()
