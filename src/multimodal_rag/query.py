from __future__ import annotations

import argparse
import json
import logging

from multimodal_rag.config import SearchMode, get_settings
from multimodal_rag.core.models import SearchResult
from multimodal_rag.database import get_repository
from multimodal_rag.pipeline.embedding import get_embedding_engine
from multimodal_rag.search.hybrid import hybrid_search
from multimodal_rag.search.keyword import run_keyword_search
from multimodal_rag.search.reranker import CrossEncoderReranker
from multimodal_rag.search.typo import prepare_query
from multimodal_rag.utils.api_clients import generate_rag_answer
from multimodal_rag.utils.token_tracker import TokenTracker

logger = logging.getLogger("mrag-query")


def _make_reranker(settings) -> CrossEncoderReranker:
    return CrossEncoderReranker(
        model_name=settings.RERANKER_MODEL,
        device=settings.device,
        top_n=settings.RERANKER_TOP_N,
    )


def _run_search(
    settings,
    repo,
    embedder,
    query: str,
    mode: str,
    top_k: int,
    folder: str | None,
    rerank: bool,
):
    if mode == SearchMode.KEYWORD.value:
        return run_keyword_search(settings, repo, query, top_k, folder)
    if embedder is None:
        raise RuntimeError(
            "Embedding engine is required for vector search; use --mode keyword "
            "for embedding-free retrieval."
        )
    query_vector = embedder.embed_query(query)
    if mode == SearchMode.CHUNK.value:
        candidate_k = max(top_k * 5, settings.RERANKER_TOP_N) if rerank else top_k
        results = repo.search(
            query_vector, top_k=candidate_k, record_types=["chunk"], folder_prefix=folder
        )
        if rerank and results:
            results = _make_reranker(settings).rerank(query, results, top_k)
        return results, []
    if mode == SearchMode.SUMMARY.value:
        results = repo.search(
            query_vector, top_k=top_k, record_types=["summary"], folder_prefix=folder
        )
        return results, []
    reranker = _make_reranker(settings) if rerank else None
    return hybrid_search(
        repo,
        query,
        query_vector,
        top_k=top_k,
        rrf_k=settings.HYBRID_RRF_K,
        reranker=reranker,
        rerank=rerank,
        rerank_top_n=settings.RERANKER_TOP_N,
        folder_prefix=folder,
        summary_weight=settings.HYBRID_SUMMARY_WEIGHT,
    )


def run_search(
    settings,
    repo,
    embedder,
    query: str,
    mode: str,
    top_k: int,
    folder: str | None,
    rerank: bool,
    tracker=None,
    *,
    prepared: bool = False,
):
    if not prepared:
        query = prepare_query(settings, repo, query, tracker)
    return _run_search(settings, repo, embedder, query, mode, top_k, folder, rerank)


def _run_auto_search(
    settings,
    repo,
    embedder,
    query: str,
    top_k: int,
    folder: str | None,
    rerank: bool,
):
    if embedder is None:
        logger.info("auto: embeddings unavailable, using keyword search")
        return run_keyword_search(settings, repo, query, top_k, folder) + (
            SearchMode.KEYWORD.value,
        )
    results, groups = _run_search(
        settings, repo, embedder, query, SearchMode.CHUNK.value, top_k, folder, rerank
    )
    if results:
        return results, groups, SearchMode.CHUNK.value
    logger.info("auto: chunk empty, falling back to hybrid (no answer spent)")
    results, groups = _run_search(
        settings, repo, embedder, query, SearchMode.HYBRID.value, top_k, folder, rerank
    )
    return results, groups, SearchMode.HYBRID.value


def run_auto_search(
    settings,
    repo,
    embedder,
    query: str,
    top_k: int,
    folder: str | None,
    rerank: bool,
    tracker=None,
    *,
    prepared: bool = False,
):
    """AUTO retrieval: chunk first, empty results fall back to hybrid.

    L1 of the AUTO strategy — costs no LLM call unless typo correction is set
    to LLM. Returns (results, groups, mode_used).
    """
    if not prepared:
        query = prepare_query(settings, repo, query, tracker)
    return _run_auto_search(settings, repo, embedder, query, top_k, folder, rerank)


def run_auto_query(
    settings,
    repo,
    embedder,
    query: str,
    top_k: int,
    folder: str | None,
    rerank: bool,
    answer_fn=None,
    tracker=None,
):
    """AUTO end-to-end: L1 (empty chunk -> hybrid) plus L2 (abstaining chunk
    answer -> one hybrid retry). answer_fn(results) -> str|None; None skips
    answering. Returns (results, groups, answer, mode_used).
    """
    from multimodal_rag.utils.api_clients import is_abstention_answer

    prepared = prepare_query(settings, repo, query, tracker)
    results, groups, used = _run_auto_search(
        settings, repo, embedder, prepared, top_k, folder, rerank
    )
    answer = ""
    if answer_fn is not None and results:
        answer = answer_fn(results) or ""
        if used == SearchMode.CHUNK.value and answer and is_abstention_answer(answer):
            logger.info("auto: chunk answer abstained, retrying once with hybrid")
            results, groups = _run_search(
                settings,
                repo,
                embedder,
                prepared,
                SearchMode.HYBRID.value,
                top_k,
                folder,
                rerank,
            )
            answer = ""
            if results:
                answer = answer_fn(results) or ""
            used = SearchMode.HYBRID.value
    return results, groups, answer, used


def print_results(results: list[SearchResult], groups, as_json: bool) -> None:
    if as_json:
        print(
            json.dumps(
                {
                    "results": [
                        {
                            "score": result.score,
                            "record_type": result.record.record_type,
                            "source_path": result.record.source_path,
                            "filename": result.record.filename,
                            "timestamp_start": result.record.timestamp_start,
                            "timestamp_end": result.record.timestamp_end,
                            "content": result.record.content,
                        }
                        for result in results
                    ],
                    "files": [
                        {
                            "source_path": group.source_path,
                            "filename": group.filename,
                            "summary": group.summary,
                            "score": group.best_score,
                        }
                        for group in groups
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if not results:
        print("No results.")
        return
    for index, result in enumerate(results, start=1):
        record = result.record
        stamp = f" @ {record.timestamp_start:.2f}s" if record.timestamp_start is not None else ""
        snippet = record.content.replace("\n", " ")
        if len(snippet) > 200:
            snippet = snippet[:200] + "..."
        print(f"{index:>2}. [{result.score:.3f}] {record.record_type}  {record.filename}{stamp}")
        print(f"    {snippet}")
    if groups:
        print("\nMatched files:")
        for group in groups:
            print(f"  - {group.filename}: {(group.summary or '')[:100]}")


def synthesize_answer(settings, tracker, question: str, results: list[SearchResult]):
    if not results:
        return None
    try:
        answer = generate_rag_answer(settings, tracker, question, results)
    except Exception as exc:  # noqa: BLE001
        print(f"\n[answer failed: {type(exc).__name__}: {exc}]")
        return None
    if answer is None:
        print("\n[answer skipped: no TEXT_LLM_PROVIDER/API key configured]")
    return answer


def _handle(settings, repo, embedder, tracker, args, query: str) -> int:
    before = tracker.snapshot()
    answer = ""
    if args.mode == SearchMode.AUTO.value:
        answer_fn = None
        if args.answer:

            def answer_fn(res):
                return synthesize_answer(settings, tracker, query, res)

        results, groups, answer, used = run_auto_query(
            settings,
            repo,
            embedder,
            query,
            args.top_k,
            args.folder,
            args.rerank,
            answer_fn,
            tracker,
        )
        print(f"[auto] retrieval mode used: {used}")
    else:
        results, groups = run_search(
            settings,
            repo,
            embedder,
            query,
            args.mode,
            args.top_k,
            args.folder,
            args.rerank,
            tracker,
        )
        if args.answer and not args.json:
            answer = synthesize_answer(settings, tracker, query, results) or ""
    print_results(results, groups, args.json)
    if answer and not args.json:
        print("\nAnswer:\n" + answer)
    usage = TokenTracker.delta(before, tracker.snapshot())
    print(f"\n[tokens] request: {TokenTracker.format_usage(usage)}")
    print(f"[tokens] session: {TokenTracker.format_usage(tracker.snapshot())}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mrag-query", description="Query the RAG index")
    parser.add_argument("query", nargs="?", help="question / search text")
    parser.add_argument("-i", "--interactive", action="store_true", help="interactive REPL")
    parser.add_argument(
        "--mode",
        choices=["auto", "chunk", "summary", "hybrid", "keyword"],
        default=None,
    )
    parser.add_argument("-k", "--top-k", type=int, default=None)
    parser.add_argument("--folder", default=None, help="restrict to a source_path prefix")
    parser.add_argument(
        "--answer", action="store_true", help="synthesize an answer via the text LLM"
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--rerank", dest="rerank", action="store_true", default=None)
    parser.add_argument("--no-rerank", dest="rerank", action="store_false")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = get_settings()
    if args.mode is None:
        args.mode = settings.SEARCH_MODE.value
    if args.top_k is None:
        args.top_k = settings.SEARCH_TOP_K
    if args.rerank is None:
        args.rerank = settings.active_reranker != "NONE"

    tracker = TokenTracker()
    repo = get_repository(settings)
    repo.initialize()
    # Keyword-only retrieval deliberately avoids loading the embedding model.
    embedder = None
    if args.mode != SearchMode.KEYWORD.value:
        try:
            embedder = get_embedding_engine(settings, tracker)
        except Exception as exc:
            if args.mode != SearchMode.AUTO.value:
                raise
            logger.warning("embeddings unavailable; auto will use keyword-only: %s", exc)

    try:
        if args.interactive:
            print("Interactive query mode. Type 'exit' to quit.")
            while True:
                try:
                    query = input("query> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not query:
                    continue
                if query.lower() in {"exit", "quit", ":q"}:
                    break
                _handle(settings, repo, embedder, tracker, args, query)
            return 0
        if not args.query:
            build_parser().print_help()
            return 2
        return _handle(settings, repo, embedder, tracker, args, args.query)
    finally:
        repo.close()


if __name__ == "__main__":
    raise SystemExit(main())
