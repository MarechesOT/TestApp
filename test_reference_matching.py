import unittest
from unittest.mock import patch

import sources_sidebar


class ReferenceMatchingTests(unittest.TestCase):
    def test_keyboard_layout_conversion(self):
        self.assertEqual(sources_sidebar.convert_hebrew_keyboard_candidate("אשמטש"), "tanya")
        self.assertEqual(sources_sidebar.convert_latin_keyboard_candidate("tanya"), "אשמטש")

    def test_hebrew_layout_mistype_uses_only_a_known_alias(self):
        def find_alias(query):
            if query.strip().lower() == "tanya":
                return {
                    "alias": "Tanya",
                    "full_title": "Likutei Amarim Tanya",
                    "sefaria_ref": "Tanya",
                }
            return None

        with patch.object(sources_sidebar, "resolve_source_alias", side_effect=find_alias):
            result = sources_sidebar.resolve_source_query_candidates(
                "אשמטש 2:1",
                known_titles=[],
            )

        self.assertEqual(result["alias_hit"]["full_title"], "Likutei Amarim Tanya")
        self.assertIn("Tanya 2:1", result["sefaria_queries"])

    def test_ordinary_english_is_not_rewritten_into_a_reference(self):
        with patch.object(sources_sidebar, "resolve_source_alias", return_value=None):
            result = sources_sidebar.resolve_source_query_candidates(
                "Rashi",
                known_titles=["Reishis Chochma"],
            )

        self.assertIsNone(result["alias_hit"])
        self.assertEqual(result["sefaria_queries"], ["Rashi"])

    def test_only_clear_natural_questions_are_sent_to_ai_resolution(self):
        self.assertTrue(sources_sidebar._looks_like_natural_question("Where is this discussed"))
        self.assertFalse(sources_sidebar._looks_like_natural_question("random five word source query"))


if __name__ == "__main__":
    unittest.main()
