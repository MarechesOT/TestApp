import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import db


class RichRecordStorageTests(unittest.TestCase):
    def test_rich_text_survives_saves_that_omit_html(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            history_db = Path(temp_dir) / "history.db"
            with patch.object(db, "HISTORY_DB_PATH", history_db):
                record = db.upsert_haara_record(
                    name="",
                    title="Rich text",
                    body="Bold text",
                    body_html="<p><b>Bold text</b></p>",
                )
                db.upsert_haara_record(
                    name="",
                    title="Rich text",
                    body="Updated text",
                    record_id=record["id"],
                )
                saved = db.get_haara_record(record["id"])

        self.assertIn("<b>", saved["body_html"])
        self.assertEqual(saved["body"], "Updated text")


if __name__ == "__main__":
    unittest.main()
