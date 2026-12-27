"""mrag-db-copy safety regression tests."""

from __future__ import annotations

import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from multimodal_rag.config import Settings
from multimodal_rag.database import migrate


class FakeRepository:
    def __init__(self, records: int) -> None:
        self.records = records
        self.initialized = False
        self.closed = False
        self.cleared = False
        self.reindexed = False

    def initialize(self) -> None:
        self.initialized = True

    def close(self) -> None:
        self.closed = True

    def get_stats(self) -> dict[str, int]:
        return {"total_records": self.records}

    def clear(self) -> int:
        self.cleared = True
        return self.records

    def reindex(self) -> None:
        self.reindexed = True


class MigrationSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.root = Path(self._temporary.name)

    def run_copy(
        self,
        *,
        source_records: int = 2,
        target_records: int = 1,
        extra_args: list[str] | None = None,
        dimension_error: str | None = None,
        copy_error: Exception | None = None,
    ) -> tuple[int, str, str, FakeRepository, FakeRepository]:
        settings = Settings(
            _env_file=None,
            ACTIVE_DB_ENGINE="LANCEDB",
            STATE_DB_PATH=str(self.root / "state.db"),
        )
        source = FakeRepository(source_records)
        target = FakeRepository(target_records)
        repositories = iter((source, target))
        arguments = [
            "--from",
            "LANCEDB",
            "--to",
            "POSTGRES",
            "--no-state",
            *(extra_args or []),
        ]
        stdout = StringIO()
        stderr = StringIO()

        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(migrate, "get_settings", return_value=settings))
            stack.enter_context(
                mock.patch.object(
                    migrate,
                    "_make_repo",
                    side_effect=lambda *_args, **_kwargs: next(repositories),
                )
            )
            stack.enter_context(
                mock.patch.object(
                    migrate,
                    "preflight_dimension",
                    return_value=dimension_error,
                )
            )
            if copy_error is not None:
                stack.enter_context(
                    mock.patch.object(migrate, "copy_records", side_effect=copy_error)
                )
            with redirect_stdout(stdout), redirect_stderr(stderr):
                result = migrate.main(arguments)

        return result, stdout.getvalue(), stderr.getvalue(), source, target

    def test_nonempty_target_requires_replace(self) -> None:
        result, _stdout, stderr, _source, target = self.run_copy()
        self.assertEqual(result, 2)
        self.assertFalse(target.cleared)
        self.assertIn("rerun with --replace", stderr)

    def test_replace_requires_yes(self) -> None:
        result, _stdout, stderr, _source, target = self.run_copy(extra_args=["--replace"])
        self.assertEqual(result, 2)
        self.assertFalse(target.cleared)
        self.assertIn("without --yes", stderr)

    def test_dimension_mismatch_is_reported_before_clearing_target(self) -> None:
        result, _stdout, stderr, _source, target = self.run_copy(
            extra_args=["--replace", "--yes"],
            dimension_error="vector dimension mismatch",
        )
        self.assertEqual(result, 2)
        self.assertFalse(target.cleared)
        self.assertIn("vector dimension mismatch", stderr)

    def test_copy_failure_after_clear_is_reported(self) -> None:
        result, stdout, stderr, source, target = self.run_copy(
            extra_args=["--replace", "--yes"],
            copy_error=RuntimeError("backend went away"),
        )
        self.assertEqual(result, 1)
        self.assertTrue(target.cleared)
        self.assertFalse(target.reindexed)
        self.assertTrue(source.closed)
        self.assertTrue(target.closed)
        self.assertIn("cleared 1 target record", stdout)
        self.assertIn("copy failed after clearing the target", stderr)
        self.assertIn("source store is untouched", stderr)
        self.assertIn("backend went away", stderr)

    def test_empty_source_is_rejected_before_clearing_target(self) -> None:
        result, _stdout, stderr, _source, target = self.run_copy(
            source_records=0,
            extra_args=["--replace", "--yes"],
        )
        self.assertEqual(result, 1)
        self.assertFalse(target.cleared)
        self.assertIn("source store is empty", stderr)


if __name__ == "__main__":
    unittest.main()
