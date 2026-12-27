"""Queue and worker regression tests using a temporary SQLite state store."""

from __future__ import annotations

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from multimodal_rag.ingestion.queue import IngestQueue
from multimodal_rag.ingestion.state import PROCESSED, PROCESSING, StateStore
from multimodal_rag.ingestion.worker import IngestionWorker


class IngestionTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.root = Path(self._temporary.name)
        self.store = StateStore(self.root / "state.db")
        self.queue = IngestQueue(self.store, max_retries=3)

    def make_dirs(self) -> tuple[Path, Path, Path, Path]:
        inbox = self.root / "inbox"
        processing = self.root / "processing"
        processed = self.root / "processed"
        failed = self.root / "failed"
        for directory in (inbox, processing, processed, failed):
            directory.mkdir(parents=True, exist_ok=True)
        return inbox, processing, processed, failed


class QueueTests(IngestionTestCase):
    def test_claim_is_atomic_with_two_workers(self) -> None:
        self.queue.enqueue_path(self.root / "a.txt")
        self.queue.enqueue_path(self.root / "b.txt")
        barrier = threading.Barrier(2)

        def claim() -> object:
            barrier.wait(timeout=5)
            return self.queue.claim()

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(claim), pool.submit(claim)]
            records = [future.result(timeout=10) for future in futures]

        self.assertNotIn(None, records)
        self.assertEqual(len({record.id for record in records}), 2)
        for record in records:
            current = self.store.get(record.id)
            self.assertEqual(current.status, PROCESSING)
            self.assertEqual(current.attempts, 1)

    def test_claim_returns_none_when_no_discovered_rows_remain(self) -> None:
        self.assertIsNone(self.queue.claim())


class WorkerTests(IngestionTestCase):
    def make_worker(
        self,
        processed_dir: Path,
        inbox_dir: Path,
        on_path_moved,
        handled: list[Path],
    ) -> IngestionWorker:
        def handler(path: Path, _record) -> str:
            handled.append(path)
            return "queued"

        return IngestionWorker(
            queue=self.queue,
            handlers={"document": handler},
            processing_dir=self.root / "processing",
            processed_dir=processed_dir,
            failed_dir=self.root / "failed",
            worker_count=1,
            file_stable_seconds=0,
            inbox_dir=inbox_dir,
            on_path_moved=on_path_moved,
        )

    def test_success_moves_file_and_updates_state_and_index_path(self) -> None:
        inbox, processing, processed, _ = self.make_dirs()
        source = inbox / "report.txt"
        source.write_text("one two three", encoding="utf-8")
        self.queue.enqueue_path(source)
        record = self.queue.claim()
        self.assertIsNotNone(record)
        self.assertEqual(record.status, PROCESSING)

        handled: list[Path] = []
        moved: list[tuple[Path, Path]] = []
        worker = self.make_worker(
            processed,
            inbox,
            lambda old, new: moved.append((Path(old), Path(new))),
            handled,
        )

        with mock.patch.object(worker, "_wait_until_stable", return_value=True):
            worker._process(record)

        final_record = self.store.get(record.id)
        final_path = Path(final_record.path)
        self.assertEqual(final_record.status, PROCESSED)
        self.assertFalse(source.exists())
        self.assertEqual(final_path.parent, processed)
        self.assertTrue(final_path.is_file())
        self.assertEqual(len(handled), 1)
        self.assertEqual(handled[0].parent, processing)
        self.assertEqual(moved, [(processing / "report.txt", final_path)])

    def test_index_path_rewrite_failure_does_not_abort_completion(self) -> None:
        inbox, _, processed, _ = self.make_dirs()
        source = inbox / "report.txt"
        source.write_text("one two three", encoding="utf-8")
        self.queue.enqueue_path(source)
        record = self.queue.claim()
        self.assertIsNotNone(record)

        def fail_rewrite(_old: Path, _new: Path) -> None:
            raise RuntimeError("index unavailable")

        worker = self.make_worker(processed, inbox, fail_rewrite, [])

        with mock.patch.object(worker, "_wait_until_stable", return_value=True):
            with self.assertLogs("multimodal_rag.ingestion.worker", level="ERROR") as logs:
                worker._process(record)

        final_record = self.store.get(record.id)
        self.assertEqual(final_record.status, PROCESSED)
        self.assertTrue(Path(final_record.path).is_file())
        self.assertTrue(
            any("Failed to rewrite indexed source_path" in line for line in logs.output)
        )


if __name__ == "__main__":
    unittest.main()
