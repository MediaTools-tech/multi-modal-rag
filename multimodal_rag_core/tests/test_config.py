"""Startup filesystem regression tests."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from multimodal_rag.config import Settings

DIR_FIELDS = (
    "DATA_DIR",
    "INBOX_DIR",
    "PROCESSING_DIR",
    "PROCESSED_DIR",
    "FAILED_DIR",
    "VLM_CACHE_DIR",
    "LANCEDB_DIR",
)


class EnsureDataDirsTests(unittest.TestCase):
    def test_chmod_failure_does_not_abort_startup(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings = Settings(
                _env_file=None,
                ACTIVE_DB_ENGINE="LANCEDB",
                DATA_DIR=str(root / "data"),
                INBOX_DIR=str(root / "data" / "inbox"),
                PROCESSING_DIR=str(root / "data" / "processing"),
                PROCESSED_DIR=str(root / "data" / "processed"),
                FAILED_DIR=str(root / "data" / "failed"),
                VLM_CACHE_DIR=str(root / "data" / "vlm_cache"),
                LANCEDB_DIR=str(root / "data" / "lancedb_lakehouse"),
            )

            with mock.patch("os.chmod", side_effect=OSError("permission unsupported")):
                settings.ensure_data_dirs()

            for field in DIR_FIELDS:
                self.assertTrue(Path(getattr(settings, field)).is_dir(), field)


if __name__ == "__main__":
    unittest.main()
