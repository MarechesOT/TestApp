"""Safe, local-only import of data from an older app installation."""

from __future__ import annotations

import os
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from db import BASE_DIR, DATA_DIR, LIBRARY_DIR

_SQLITE_EXTENSIONS = {".db", ".sqlite", ".sqlite3"}
_SQLITE_SIDECARS = ("-wal", "-shm", "-journal")


def _sqlite_files(root: Path) -> List[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and path.suffix.lower() in _SQLITE_EXTENSIONS
    )


def _open_readonly_sqlite(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def _validate_sqlite(path: Path) -> None:
    conn = _open_readonly_sqlite(path)
    try:
        result = conn.execute("PRAGMA integrity_check").fetchone()
        if not result or result[0] != "ok":
            raise ValueError(f"Database integrity check failed: {path.name}")
    finally:
        conn.close()


def _overlay_files(source: Path, destination: Path) -> int:
    copied = 0
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.rglob("*"):
        if path.is_symlink():
            continue
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() in _SQLITE_EXTENSIONS or path.name.endswith(_SQLITE_SIDECARS):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied += 1
    return copied


def _backup_sqlite(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    for suffix in _SQLITE_SIDECARS:
        sidecar = Path(str(destination) + suffix)
        if sidecar.exists():
            sidecar.unlink()
    if destination.exists():
        destination.unlink()
    source_conn = _open_readonly_sqlite(source)
    destination_conn = sqlite3.connect(str(destination))
    try:
        source_conn.backup(destination_conn)
        result = destination_conn.execute("PRAGMA integrity_check").fetchone()
        if not result or result[0] != "ok":
            raise ValueError(f"Imported database integrity check failed: {source.name}")
    finally:
        destination_conn.close()
        source_conn.close()


def _copy_current_tree(source: Path, destination: Path) -> None:
    if source.exists():
        shutil.copytree(source, destination, symlinks=True, dirs_exist_ok=True)
    else:
        destination.mkdir(parents=True, exist_ok=True)


def import_legacy_app_data(source_root: str) -> Dict[str, object]:
    """Stage old data, validate databases, then atomically swap with a local backup."""
    root = Path(source_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Select the old app's folder.")
    if root == BASE_DIR.resolve():
        raise ValueError("Choose a different folder; the selected folder is this app.")

    source_data = root / "data"
    source_library = root / "library"
    if not source_data.is_dir() and not source_library.is_dir():
        raise ValueError("The selected folder does not contain a data or library folder.")

    source_databases = _sqlite_files(source_data) if source_data.is_dir() else []
    for database in source_databases:
        _validate_sqlite(database)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    staging_root = BASE_DIR / f".legacy-import-staging-{stamp}"
    backup_root = BASE_DIR / "backups" / f"before-legacy-import-{stamp}"
    staged_data = staging_root / "data"
    staged_library = staging_root / "library"
    staged_data.mkdir(parents=True)
    staged_library.mkdir(parents=True)

    imported_files = 0
    try:
        _copy_current_tree(DATA_DIR, staged_data)
        _copy_current_tree(LIBRARY_DIR, staged_library)
        if source_data.is_dir():
            imported_files += _overlay_files(source_data, staged_data)
            for database in source_databases:
                relative = database.relative_to(source_data)
                _backup_sqlite(database, staged_data / relative)
        if source_library.is_dir():
            imported_files += _overlay_files(source_library, staged_library)
    except Exception:
        shutil.rmtree(staging_root)
        raise

    targets: List[Tuple[Path, Path, Path]] = [
        (DATA_DIR, staged_data, backup_root / "data"),
        (LIBRARY_DIR, staged_library, backup_root / "library"),
    ]
    moved: List[Tuple[Path, Path]] = []
    installed: List[Tuple[Path, Path]] = []
    try:
        for target, staged, backup in targets:
            backup.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                os.replace(target, backup)
                moved.append((target, backup))
            os.replace(staged, target)
            installed.append((target, staged))
    except Exception:
        for target, staged in reversed(installed):
            if target.exists():
                os.replace(target, staged)
        for target, backup in reversed(moved):
            if backup.exists():
                os.replace(backup, target)
        shutil.rmtree(staging_root)
        raise

    for folder in (staged_data, staged_library, staging_root):
        if folder.exists():
            folder.rmdir()
    return {
        "backup_path": str(backup_root),
        "database_count": len(source_databases),
        "file_count": imported_files,
    }
