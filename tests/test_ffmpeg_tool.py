"""ffmpeg download/extraction regression tests."""

from __future__ import annotations

import io
import os
import stat
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from multimodal_rag.utils.ffmpeg_tool import _exe_name, _extract_ffmpeg


@unittest.skipIf(os.name == "nt", "Linux tar.xz extraction path")
class TarFfmpegExtractionTests(unittest.TestCase):
    def test_tar_xz_ffmpeg_is_extracted_and_made_executable(self) -> None:
        payload = b"#!/bin/sh\necho ffmpeg\n"
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "ffmpeg-release-amd64-static.tar.xz"
            with tarfile.open(archive, "w:xz") as tf:
                info = tarfile.TarInfo("ffmpeg-test/ffmpeg")
                info.size = len(payload)
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(payload))

            dest_dir = root / "out"
            dest_dir.mkdir()
            dest = _extract_ffmpeg(archive, dest_dir)

            self.assertEqual(dest.name, _exe_name())
            self.assertEqual(dest.read_bytes(), payload)
            self.assertTrue(dest.stat().st_mode & stat.S_IXUSR)


if __name__ == "__main__":
    unittest.main()
