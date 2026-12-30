import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import db
from pdf_epub_bank import import_text_source


class TextSourceTests(unittest.TestCase):
    def test_txt_source_is_indexed_and_searchable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "notes.txt"
            source.write_text("בראשית ברא אלהים\n\nמראי מקום חשוב", encoding="utf-8")
            with patch.object(db, "SOURCE_BANK_DB_PATH", root / "source_bank.db"):
                db.init_source_bank_db()
                book_id = import_text_source(source)
                hits = db.search_source_bank("בראשית", limit=5)

        self.assertGreater(book_id, 0)
        self.assertTrue(any("בראשית" in hit["content"] for hit in hits))
        self.assertTrue(any(hit["book_title"] == "TXT: notes" for hit in hits))


if __name__ == "__main__":
    unittest.main()
