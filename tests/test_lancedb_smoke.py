"""Keyword-only LanceDB ingestion smoke test."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from multimodal_rag.config import Settings
from multimodal_rag.database.lancedb_provider import LanceDBProvider
from multimodal_rag.ingestion.queue import IngestQueue
from multimodal_rag.ingestion.state import PROCESSED, StateStore
from multimodal_rag.ingestion.worker import IngestionWorker
from multimodal_rag.pipeline.context import build_context
from multimodal_rag.pipeline.registry import build_handlers

HAS_LANCEDB = (
    importlib.util.find_spec("lancedb") is not None
    and importlib.util.find_spec("pyarrow") is not None
)


@unittest.skipUnless(HAS_LANCEDB, "lancedb/pyarrow not installed")
class KeywordOnlyLanceDBTests(unittest.TestCase):
    def test_document_ingests_and_is_searchable_without_embeddings(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        inbox = root / "inbox"
        inbox.mkdir(parents=True)
        source = inbox / "sample.txt"
        source.write_text(
            "Quarterly report for invoice 1234567 about solar panels.\n",
            encoding="utf-8",
        )

        settings = Settings(
            _env_file=None,
            SYSTEM_MODE="MULTI_MODAL_RAG",
            ACTIVE_DB_ENGINE="LANCEDB",
            EMBEDDING_PROVIDER="NONE",
            SEARCH_MODE="keyword",
            SUMMARY_PROVIDER="LOCAL",
            RERANKER_PROVIDER="NONE",
            VLM_PROVIDER="NONE",
            DOC_USE_OCR=False,
            DATA_DIR=str(root / "data"),
            INBOX_DIR=str(inbox),
            PROCESSING_DIR=str(root / "processing"),
            PROCESSED_DIR=str(root / "processed"),
            FAILED_DIR=str(root / "failed"),
            STATE_DB_PATH=str(root / "state.db"),
            LANCEDB_DIR=str(root / "lancedb"),
            VLM_CACHE_DIR=str(root / "vlm_cache"),
        )
        settings.ensure_data_dirs()

        state = StateStore(settings.STATE_DB_PATH)
        queue = IngestQueue(state, max_retries=1)
        context = build_context(settings, require_embedder=False)
        self.addCleanup(context.repository.close)
        self.assertIsNotNone(context.repository)

        queue.enqueue_path(source)
        record = queue.claim()
        self.assertIsNotNone(record)
        worker = IngestionWorker(
            queue=queue,
            handlers=build_handlers(context),
            processing_dir=settings.PROCESSING_DIR,
            processed_dir=settings.PROCESSED_DIR,
            failed_dir=settings.FAILED_DIR,
            worker_count=1,
            file_stable_seconds=0,
            inbox_dir=settings.INBOX_DIR,
            reindex=context.repository.reindex,
        )

        worker._process(record)

        final = state.get(record.id)
        self.assertIsNotNone(final)
        self.assertEqual(final.status, PROCESSED)
        self.assertTrue(Path(final.path).is_file())

        results = context.repository.search_lexical("invoice 1234567", top_k=5)
        self.assertTrue(results)
        self.assertEqual(results[0].record.filename, "sample.txt")

    def test_clear_rebuilds_uninitialized_provider_after_dimension_mismatch(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        lancedb_dir = str(root / "lancedb")

        old_settings = Settings(
            _env_file=None,
            ACTIVE_DB_ENGINE="LANCEDB",
            EMBEDDING_PROVIDER="NONE",
            EMBEDDING_DIMENSION=768,
            LANCEDB_DIR=lancedb_dir,
        )
        old_provider = LanceDBProvider(old_settings)
        old_provider.initialize()
        old_provider.close()

        new_settings = Settings(
            _env_file=None,
            ACTIVE_DB_ENGINE="LANCEDB",
            EMBEDDING_PROVIDER="LOCAL",
            EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2",
            EMBEDDING_DIMENSION=384,
            LANCEDB_DIR=lancedb_dir,
        )
        fresh_provider = LanceDBProvider(new_settings)
        self.addCleanup(fresh_provider.close)
        removed = fresh_provider.clear()
        self.assertEqual(removed, 0)
        self.assertEqual(fresh_provider._read_vector_dim(), 384)
        self.assertEqual(fresh_provider.get_stats()["total_records"], 0)


if __name__ == "__main__":
    unittest.main()
