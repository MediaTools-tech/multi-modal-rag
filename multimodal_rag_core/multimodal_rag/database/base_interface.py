from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

from multimodal_rag.core.models import SearchResult, VectorRecord


class DocumentRepository(ABC):
    """Storage-agnostic interface for chunk/summary storage and retrieval."""

    @abstractmethod
    def initialize(self) -> None:
        ...

    @abstractmethod
    def insert(self, records: list[VectorRecord]) -> int:
        ...

    @abstractmethod
    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        record_types: list[str] | None = None,
        folder_prefix: str | None = None,
    ) -> list[SearchResult]:
        ...

    @abstractmethod
    def search_lexical(
        self,
        query: str,
        top_k: int = 50,
        record_types: list[str] | None = None,
        folder_prefix: str | None = None,
    ) -> list[SearchResult]:
        ...

    def lexical_vocabulary(self, max_terms: int = 50000) -> dict[str, int]:
        """Indexed word forms and frequencies used by local typo correction.

        Optional capability: backends that cannot cheaply provide it return an
        empty mapping and local correction becomes a no-op.
        """
        return {}

    def iter_records(self, batch_size: int = 500) -> Iterator[list[VectorRecord]]:
        """Yield all stored records in batches for cross-engine migration.

        Optional capability: backends that cannot export records yield nothing.
        """
        return iter(())

    def iter_missing_vectors(self, batch_size: int = 500) -> Iterator[list[VectorRecord]]:
        """Yield records stored without embeddings (keyword-only ingestion).

        Uses ``iter_records`` so both engines share one implementation; the
        caller groups by ``source_path`` and re-embeds whole files in place.
        """
        batch: list[VectorRecord] = []
        for records in self.iter_records(batch_size):
            for record in records:
                if record.vector is not None and len(record.vector) > 0:
                    continue
                batch.append(record)
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
        if batch:
            yield batch

    @abstractmethod
    def get_by_file_hash(self, file_hash: str) -> list[VectorRecord]:
        ...

    @abstractmethod
    def get_file_chunks(self, source_path: str) -> list[VectorRecord]:
        ...

    @abstractmethod
    def delete_by_path(self, source_path: str) -> int:
        ...

    @abstractmethod
    def delete_by_folder(self, folder_path: str) -> int:
        ...

    @abstractmethod
    def update_source_path(self, old_path: str, new_path: str) -> int:
        """Rewrite ``source_path`` (and ``parent_directory``) after a file move.

        Managed inbox files are staged through ``processing/`` and moved to
        ``processed/``/``failed/`` after indexing, so vectors must follow the
        file or later deletes/backfills/search scoping will not find them.
        Returns the number of records updated.
        """
        ...

    @abstractmethod
    def clear(self) -> int:
        """Delete ALL records (full reset). Returns the deleted count."""
        ...

    @abstractmethod
    def indexed_file_hashes(self) -> set[str]:
        """Distinct non-empty file_hash values present in the store."""
        ...

    @abstractmethod
    def indexed_paths(self) -> set[str]:
        """Distinct source_path values present in the store."""
        ...

    @abstractmethod
    def get_stats(self) -> dict[str, int]:
        ...

    @abstractmethod
    def reindex(self) -> None:
        ...

    def close(self) -> None:
        return None

    def insert_chunk(
        self,
        chunk_id: str,
        vector: list[float],
        text_content: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        try:
            normalized_id = str(uuid.UUID(str(chunk_id)))
        except (ValueError, AttributeError, TypeError):
            # Non-UUID ids are namespaced so uuid-keyed backends still accept them.
            normalized_id = str(uuid.uuid5(uuid.NAMESPACE_URL, str(chunk_id)))
        record = VectorRecord(
            id=normalized_id,
            vector=vector,
            content=text_content,
            metadata=metadata or {},
        )
        return self.insert([record])

    def file_needs_reindex(self, source_path: str, file_hash: str) -> bool:
        existing = self.get_file_chunks(source_path)
        if not existing:
            return True
        return existing[0].file_hash != file_hash

    def hybrid_search(
        self,
        query_text: str,
        query_vector: list[float],
        limit: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        from multimodal_rag.search.hybrid import hybrid_search

        results, _ = hybrid_search(
            self, query_text, query_vector, top_k=limit, **kwargs
        )
        return results

    def hybrid_search_grouped(
        self,
        query_text: str,
        query_vector: list[float],
        limit: int = 10,
        **kwargs: Any,
    ):
        from multimodal_rag.search.hybrid import hybrid_search

        return hybrid_search(self, query_text, query_vector, top_k=limit, **kwargs)
