from __future__ import annotations

import logging
import shutil
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from multimodal_rag.core.models import VectorRecord
from multimodal_rag.ingestion.state import FileRecord
from multimodal_rag.pipeline.chunking import Chunk
from multimodal_rag.pipeline.context import PipelineContext, build_context

logger = logging.getLogger(__name__)

Handler = Callable[[Path, FileRecord], "str | None"]

MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".mp4": "video/mp4",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def build_handlers(context: PipelineContext | None = None) -> dict[str, Handler]:
    context = context or build_context()
    return {
        "document": _make_document_handler(context),
        "audio": _make_audio_handler(context),
        "video": _make_video_handler(context),
        "image": _make_image_handler(context),
        "*": _unsupported_handler,
    }


def _unsupported_handler(path: Path, record: FileRecord) -> str | None:
    logger.warning("No handler for kind=%s (%s)", record.kind, path.name)
    return None


def _mime(path: Path) -> str:
    return MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")


def _meta(path: Path, record: FileRecord, file_type: str) -> dict:
    stat = path.stat()
    return {
        "source_path": str(path),
        "filename": path.name,
        "parent_directory": str(path.parent),
        "file_type": file_type,
        "mime_type": _mime(path),
        "file_hash": getattr(record, "sha256", None) or "",
        "file_modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
    }


def _to_record(chunk: Chunk, meta: dict, total: int) -> VectorRecord:
    return VectorRecord(
        content=chunk.content,
        chunk_index=chunk.index,
        total_chunks=total,
        timestamp_start=chunk.timestamp_start,
        timestamp_end=chunk.timestamp_end,
        metadata=chunk.metadata,
        **meta,
    )


def _index_chunks(
    context: PipelineContext,
    path: Path,
    record: FileRecord,
    chunks: list[Chunk],
    file_type: str,
) -> str:
    if not chunks:
        return f"no content extracted from {path.name}"

    settings = context.settings
    meta = _meta(path, record, file_type)
    records = [_to_record(chunk, meta, len(chunks)) for chunk in chunks]

    if context.embedder is not None:
        vectors = context.embedder.embed_texts([item.content for item in records])
        if len(vectors) != len(records):
            raise RuntimeError(
                f"Embedding count mismatch for {path.name}: {len(records)} chunk(s) "
                f"but {len(vectors)} vector(s) returned; refusing to index partial data."
            )
        for item, vector in zip(records, vectors, strict=False):
            item.vector = vector
        if not records:
            return f"embedding produced no vectors for {path.name}"
    else:
        logger.info(
            "Indexing %s without embeddings; keyword search will work and "
            "vectors can be backfilled later",
            path.name,
        )

    if settings.ENABLE_DOCUMENT_SUMMARIES:
        summary = context.summarizer.build_summary_record(records)
        if summary is not None:
            if context.embedder is not None:
                summary.vector = context.embedder.embed_texts([summary.content])[0]
            records.append(summary)

    # Replace the file as a unit. The staged path alone is not enough: a
    # previous successful ingest was rewritten to processed/ (or the file was
    # moved/renamed), so also sweep any records sharing this content hash to
    # avoid orphaning an old vector set.
    stale_paths = {meta["source_path"]}
    if meta.get("file_hash"):
        try:
            for existing in context.repository.get_by_file_hash(meta["file_hash"]):
                if existing.source_path:
                    stale_paths.add(existing.source_path)
        except Exception:  # noqa: BLE001
            logger.warning(
                "Could not look up prior records for %s by hash", path.name
            )
    for source_path in stale_paths:
        context.repository.delete_by_path(source_path)
    inserted = context.repository.insert(records)
    # Index refresh is deferred: the worker flushes reindex() once the queue
    # drains (or on stop), so a backfill rebuilds the LanceDB index once, not
    # once per file. Postgres reindex() is a no-op.
    mode = "with embeddings" if context.embedder is not None else "keyword-only"
    logger.info("Indexed %s records for %s (%s)", inserted, path.name, mode)
    return f"indexed {inserted} record(s) for {path.name} ({mode})"


def _make_document_handler(context: PipelineContext) -> Handler:
    from multimodal_rag.pipeline.document_parser import parse_document

    def handler(path: Path, record: FileRecord) -> str:
        chunks = parse_document(path, context.settings)
        return _index_chunks(context, path, record, chunks, "document")

    return handler


def _make_image_handler(context: PipelineContext) -> Handler:
    from multimodal_rag.pipeline.image_parser import parse_image

    def handler(path: Path, record: FileRecord) -> str:
        chunks = parse_image(path, context.settings, vlm=context.vlm)
        if not chunks and context.vlm is None:
            return (
                f"no content extracted from {path.name}: no VLM configured "
                "(set VLM_PROVIDER to GEMINI/OPENAI/ANTHROPIC/XAI + VLM_API_KEY, or OLLAMA/LOCAL)"
                " and no OCR text found"
            )
        return _index_chunks(context, path, record, chunks, "image")

    return handler


def _make_audio_handler(context: PipelineContext) -> Handler:
    def handler(path: Path, record: FileRecord) -> str:
        if context.transcribe is None:
            raise RuntimeError(
                "Audio transcription unavailable: install faster-whisper"
            )
        chunks = context.transcribe(path)
        return _index_chunks(context, path, record, chunks, "audio")

    return handler


def _make_video_handler(context: PipelineContext) -> Handler:
    def handler(path: Path, record: FileRecord) -> str:
        settings = context.settings
        chunks: list[Chunk] = []

        if context.transcribe is not None:
            from multimodal_rag.pipeline.video_extractor import extract_audio_track

            audio_path = extract_audio_track(path, settings)
            if audio_path is not None:
                try:
                    for chunk in context.transcribe(audio_path):
                        chunk.metadata["modality"] = "audio"
                        chunks.append(chunk)
                finally:
                    shutil.rmtree(audio_path.parent, ignore_errors=True)

        if context.vlm is not None:
            from multimodal_rag.pipeline.video_extractor import extract_keyframes

            frames = extract_keyframes(path, settings)
            descriptions = context.vlm.describe_frames(
                [(frame.timestamp, frame.jpeg) for frame in frames]
            )
            for frame, description in zip(frames, descriptions, strict=False):
                if not description:
                    continue
                chunks.append(
                    Chunk(
                        content=f"[Visual @ {frame.timestamp:.2f}s] {description}",
                        index=len(chunks),
                        timestamp_start=frame.timestamp,
                        timestamp_end=frame.timestamp,
                        metadata={"modality": "visual"},
                    )
                )

        return _index_chunks(context, path, record, chunks, "video")

    return handler
