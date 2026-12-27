"""GUI facade tests that stay independent of a running Qt application."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

from multimodal_rag.gui.services import BackendService


class BackendServicePathMoveTests(unittest.TestCase):
    def test_index_rewrite_failure_is_logged_and_does_not_escape(self) -> None:
        calls: list[tuple[str, str]] = []

        class FailingRepository:
            def update_source_path(self, old: str, new: str) -> int:
                calls.append((old, new))
                raise RuntimeError("backend unavailable")

        service = BackendService.__new__(BackendService)
        service.context = SimpleNamespace(repository=FailingRepository())

        with self.assertLogs("multimodal_rag.gui.services", level="WARNING") as logs:
            service._on_path_moved(Path("/inbox/a.txt"), Path("/processed/a.txt"))

        self.assertEqual(calls, [("/inbox/a.txt", "/processed/a.txt")])
        self.assertTrue(any("source_path rewrite failed" in line for line in logs.output))

    def test_missing_context_is_a_noop(self) -> None:
        service = BackendService.__new__(BackendService)
        service.context = None
        service._on_path_moved(Path("/inbox/a.txt"), Path("/processed/a.txt"))


if __name__ == "__main__":
    unittest.main()
