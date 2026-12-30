import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import legacy_import


class LegacyImportTests(unittest.TestCase):
    def test_import_stages_data_and_keeps_a_restorable_backup(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            app_root = root / "new-app"
            old_root = root / "old-app"
            data_dir = app_root / "data"
            library_dir = app_root / "library"
            legacy_data = old_root / "data"
            legacy_library = old_root / "library"
            data_dir.mkdir(parents=True)
            library_dir.mkdir()
            legacy_data.mkdir(parents=True)
            legacy_library.mkdir()

            (data_dir / "current.txt").write_text("keep in backup", encoding="utf-8")
            (legacy_data / "config.json").write_text('{"voice_engine":"gemini"}', encoding="utf-8")
            (legacy_library / "source.txt").write_text("old source", encoding="utf-8")
            legacy_db = legacy_data / "learning.db"
            with sqlite3.connect(legacy_db) as conn:
                conn.execute("CREATE TABLE sample (value TEXT)")
                conn.execute("INSERT INTO sample VALUES ('imported')")
            conn.close()

            with (
                patch.object(legacy_import, "BASE_DIR", app_root),
                patch.object(legacy_import, "DATA_DIR", data_dir),
                patch.object(legacy_import, "LIBRARY_DIR", library_dir),
            ):
                result = legacy_import.import_legacy_app_data(str(old_root))

            self.assertTrue((data_dir / "config.json").exists())
            self.assertTrue((library_dir / "source.txt").exists())
            self.assertTrue((Path(result["backup_path"]) / "data" / "current.txt").exists())
            with sqlite3.connect(data_dir / "learning.db") as conn:
                self.assertEqual(conn.execute("SELECT value FROM sample").fetchone()[0], "imported")
            conn.close()

    def test_invalid_legacy_database_does_not_replace_current_data(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            app_root = root / "new-app"
            old_root = root / "old-app"
            data_dir = app_root / "data"
            library_dir = app_root / "library"
            legacy_data = old_root / "data"
            data_dir.mkdir(parents=True)
            library_dir.mkdir()
            legacy_data.mkdir(parents=True)
            current_file = data_dir / "current.txt"
            current_file.write_text("unchanged", encoding="utf-8")
            (legacy_data / "broken.db").write_bytes(b"not a database")

            with (
                patch.object(legacy_import, "BASE_DIR", app_root),
                patch.object(legacy_import, "DATA_DIR", data_dir),
                patch.object(legacy_import, "LIBRARY_DIR", library_dir),
            ):
                with self.assertRaises(sqlite3.DatabaseError):
                    legacy_import.import_legacy_app_data(str(old_root))

            self.assertEqual(current_file.read_text(encoding="utf-8"), "unchanged")


if __name__ == "__main__":
    unittest.main()
