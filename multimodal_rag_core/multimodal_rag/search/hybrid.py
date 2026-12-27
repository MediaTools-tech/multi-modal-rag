from __future__ import annotations

import logging
from collections import defaultdict

from multimodal_rag.core.models import FileSearchGroup, RecordType, SearchResult
from multimodal_rag.search.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


def rrf_fuse(
    ranked_lists: list[list[SearchResult]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[SearchResult]:
    """Reciprocal Rank Fusion of several ranked result lists.

    Returns new ``SearchResult`` objects whose ``score`` is the fused RRF value.
    Previously the fused score was computed only for ordering and discarded, so
    callers (and the logs below) saw a stale pre-fusion score from whichever
    list ranked the record first. The source results are left untouched.

    ``weights`` optionally scales each ranked list (for example, higher for the
    original query than for corpus-expanded keyword terms).
    """
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError("weights must match ranked_lists")
    fused: dict[str, float] = defaultdict(float)
    order: dict[str, SearchResult] = {}
    for index, ranked in enumerate(ranked_lists):
        weight = weights[index] if weights is not None else 1.0
        for rank, result in enumerate(ranked):
            record_id = result.record.id
            fused[record_id] += weight / (k + rank + 1)
            order.setdefault(record_id, result)
    fused_results = [
        SearchResult(record=result.record, score=fused[record_id], rank=result.rank)
        for record_id, result in order.items()
    ]
    fused_results.sort(key=lambda r: r.score, reverse=True)
    return fused_results


def _build_file_groups(
    results: list[SearchResult],
    max_groups: int = 10,
) -> list[FileSearchGroup]:
    """Group the *final* ranked pool by file so scores match what users see."""
    by_path: dict[str, list[SearchResult]] = defaultdict(list)
    for result in results:
        if result.record.source_path:
            by_path[result.record.source_path].append(result)

    ordered = sorted(
        by_path.items(),
        key=lambda item: max(hit.score for hit in item[1]),
        reverse=True,
    )
    groups: list[FileSearchGroup] = []
    for path, hits in ordered[:max_groups]:
        chunks = [
            hit
            for hit in hits
            if hit.record.record_type == RecordType.CHUNK.value
        ][:3]
        summary_hit = next(
            (
                hit
                for hit in hits
                if hit.record.record_type == RecordType.SUMMARY.value
            ),
            None,
        )
        representative = summary_hit or hits[0]
        record = representative.record
        groups.append(
            FileSearchGroup(
                source_path=path,
                filename=record.filename,
                file_type=record.file_type,
                summary=record.summary or record.content,
                best_score=max(hit.score for hit in hits),
                chunk_results=chunks,
            )
        )
    return groups


def hybrid_search(
    repo,
    query_text: str,
    query_vector: list[float],
    top_k: int = 10,
    rrf_k: int = 60,
    reranker: CrossEncoderReranker | None = None,
    rerank: bool = False,
    rerank_top_n: int = 15,
    include_summaries: bool = True,
    folder_prefix: str | None = None,
    summary_weight: float = 1.0,
) -> tuple[list[SearchResult], list[FileSearchGroup]]:
    """Fuse chunk-vector, summary-vector and lexical rankings with RRF."""
    top_k = max(1, top_k)
    chunk_results = repo.search(
        query_vector,
        top_k=max(top_k * 5, 25),
        record_types=[RecordType.CHUNK.value],
        folder_prefix=folder_prefix,
    )

    summary_results: list[SearchResult] = []
    if include_summaries:
        summary_results = repo.search(
            query_vector,
            top_k=top_k,
            record_types=[RecordType.SUMMARY.value],
            folder_prefix=folder_prefix,
        )

    # Keep the lexical leg chunk-only when summaries have their own vector leg:
    # letting summary rows into this list gives them a second (or third) RRF
    # vote and systematically crowds passages out of the top-k.
    lexical_results = repo.search_lexical(
        query_text,
        top_k=max(top_k * 10, 100),
        record_types=[RecordType.CHUNK.value] if include_summaries else None,
        folder_prefix=folder_prefix,
    )

    chunk_ranked = sorted(chunk_results, key=lambda r: r.score, reverse=True)
    summary_ranked = sorted(summary_results, key=lambda r: r.score, reverse=True)
    lexical_ranked = sorted(lexical_results, key=lambda r: r.score, reverse=True)

    fused = rrf_fuse(
        [chunk_ranked, summary_ranked, lexical_ranked],
        k=rrf_k,
        weights=[1.0, summary_weight, 1.0],
    )
    logger.info(
        "hybrid fused top scores: %s",
        [f"{r.score:.4f}" for r in fused[:5]],
    )

    pool_size = max(top_k, rerank_top_n) if rerank else top_k
    pool = fused[:pool_size]

    if rerank:
        if reranker is None:
            reranker = CrossEncoderReranker(top_n=rerank_top_n)
        pool = reranker.rerank(query_text, pool, top_k)
        logger.info(
            "hybrid post-rerank top scores: %s",
            [f"{r.score:.4f}" for r in pool[:5]],
        )
    else:
        logger.info("hybrid rerank skipped (rerank=False)")
        pool = pool[:top_k]

    for rank, result in enumerate(pool):
        result.rank = rank + 1

    file_groups = _build_file_groups(pool)
    return pool, file_groups
