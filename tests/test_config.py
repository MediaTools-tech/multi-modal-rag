"""Startup filesystem regression tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

from multimodal_rag import config as config_module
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


class DetectCudaTests(unittest.TestCase):
    def setUp(self) -> None:
        config_module.detect_cuda.cache_clear()
        self.addCleanup(config_module.detect_cuda.cache_clear)

    def test_cpu_only_torch_does_not_fall_back_to_nvidia_smi(self) -> None:
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.object(
                config_module.shutil, "which", return_value="/usr/bin/nvidia-smi"
            ),
            mock.patch.object(config_module.subprocess, "run") as run,
        ):
            self.assertFalse(config_module.detect_cuda())
            run.assert_not_called()

    def test_nvidia_smi_is_used_only_when_torch_is_unavailable(self) -> None:
        with (
            mock.patch.dict(sys.modules, {"torch": None}),
            mock.patch.object(
                config_module.shutil, "which", return_value="/usr/bin/nvidia-smi"
            ),
            mock.patch.object(config_module.subprocess, "run") as run,
        ):
            self.assertTrue(config_module.detect_cuda())
            run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
