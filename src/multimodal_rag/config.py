from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from enum import Enum
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

from pydantic import BaseModel, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_HOME_ENV = "MRAG_HOME"


def resolve_app_root() -> Path:
    """Cwd-independent application root for .env, state and data files."""
    env_root = os.environ.get(DEFAULT_HOME_ENV)
    if env_root:
        return Path(env_root).expanduser().resolve()
    if (Path.cwd() / ".env").is_file():
        return Path.cwd().resolve()
    return (Path.home() / ".multimodal_rag").resolve()


APP_ROOT = resolve_app_root()


def _env_files() -> list[Path]:
    """Lowest -> highest precedence. Missing files are ignored by pydantic."""
    candidates = [Path.home() / ".multimodal_rag" / ".env", Path.cwd() / ".env", APP_ROOT / ".env"]
    ordered: list[Path] = []
    for candidate in candidates:
        resolved = candidate.expanduser()
        if resolved not in ordered and resolved.is_file():
            ordered.append(resolved)
    return ordered


class SystemMode(str, Enum):
    DOC_ONLY_RAG = "DOC_ONLY_RAG"
    MULTI_MODAL_RAG = "MULTI_MODAL_RAG"


class DBEngine(str, Enum):
    POSTGRES = "POSTGRES"
    LANCEDB = "LANCEDB"


class HardwareDevice(str, Enum):
    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"


class LLMProvider(str, Enum):
    DEEPSEEK = "DEEPSEEK"
    GEMINI = "GEMINI"
    OLLAMA = "OLLAMA"
    OPENAI = "OPENAI"
    ANTHROPIC = "ANTHROPIC"
    XAI = "XAI"


class VLMProvider(str, Enum):
    GEMINI = "GEMINI"
    OLLAMA = "OLLAMA"
    NONE = "NONE"
    OPENAI = "OPENAI"
    ANTHROPIC = "ANTHROPIC"
    XAI = "XAI"
    DEEPSEEK = "DEEPSEEK"


class EmbeddingProvider(str, Enum):
    LOCAL = "LOCAL"
    GOOGLE = "GOOGLE"
    NONE = "NONE"


class RerankerProvider(str, Enum):
    LOCAL = "LOCAL"
    NONE = "NONE"


class FrameStrategy(str, Enum):
    HYBRID = "HYBRID"
    SCENE = "SCENE"
    FPS = "FPS"


class LanceIndexType(str, Enum):
    IVF_FLAT = "IVF_FLAT"
    IVF_PQ = "IVF_PQ"
    FLAT = "FLAT"


class IngestionMode(str, Enum):
    WATCH = "watch"
    SCAN = "scan"
    MANUAL = "manual"


class SearchMode(str, Enum):
    CHUNK = "chunk"
    SUMMARY = "summary"
    HYBRID = "hybrid"
    AUTO = "auto"
    KEYWORD = "keyword"


class KeywordExpansion(str, Enum):
    OFF = "OFF"
    CORPUS = "CORPUS"
    SYNONYMS = "SYNONYMS"
    CORPUS_SYNONYMS = "CORPUS+SYNONYMS"


class TypoCorrectionMode(str, Enum):
    OFF = "OFF"
    LOCAL = "LOCAL"
    LLM = "LLM"


class SummaryProvider(str, Enum):
    LOCAL = "LOCAL"
    LLM = "LLM"
    AUTO = "AUTO"


class SummaryAlgorithm(str, Enum):
    SEMANTIC_LEXRANK = "SEMANTIC_LEXRANK"
    FREQUENCY = "FREQUENCY"


class SummarySemanticUnit(str, Enum):
    CHUNK = "CHUNK"
    SENTENCE = "SENTENCE"


class GuiTheme(str, Enum):
    MIDNIGHT = "Midnight"
    GRAPHITE = "Graphite"
    OCEAN = "Ocean"
    # SUNSET = "Sunset"  # disabled for now
    DAYLIGHT = "Daylight"


DEFAULT_DB_ENGINE = DBEngine.LANCEDB

KNOWN_EMBEDDING_DIMS: dict[str, set[int]] = {
    "BAAI/bge-small-en-v1.5": {384},
    "BAAI/bge-base-en-v1.5": {768},
    "sentence-transformers/all-MiniLM-L6-v2": {384},
    "BAAI/bge-m3": {1024},
    "models/gemini-embedding-001": {768, 1536, 3072},
    "gemini-embedding-001": {768, 1536, 3072},
    "models/text-embedding-004": {256, 512, 768},
    "text-embedding-004": {256, 512, 768},
    "embed-english-v3.0": {1024},
    "embed-multilingual-v3.0": {1024},
    # EmbeddingGemma 2 (google/embeddinggemma-2): native 768d with MRL
    # truncation to 128/256/512. One HF checkpoint; the :suffix selects which
    # modality encoders load (same shared vector space). Bare id = full.
    "google/embeddinggemma-2": {128, 256, 512, 768},
    "google/embeddinggemma-2:text-only": {128, 256, 512, 768},
    "google/embeddinggemma-2:text-vision": {128, 256, 512, 768},
    "google/embeddinggemma-2:text-audio": {128, 256, 512, 768},
    "google/embeddinggemma-2:full": {128, 256, 512, 768},
}

#: Approximate input-token windows for supported embedding models. Used to keep
#: both chunks and generated summaries inside the window the embedder can
#: actually read; vector dimension is deliberately not part of this calculation.
KNOWN_EMBEDDING_MAX_TOKENS: dict[str, int] = {
    "sentence-transformers/all-MiniLM-L6-v2": 256,
    "BAAI/bge-small-en-v1.5": 512,
    "BAAI/bge-base-en-v1.5": 512,
    "BAAI/bge-m3": 8192,
    "models/gemini-embedding-001": 2048,
    "gemini-embedding-001": 2048,
    "models/text-embedding-004": 2048,
    "text-embedding-004": 2048,
    "embed-english-v3.0": 512,
    "embed-multilingual-v3.0": 512,
}

#: Conservative window for unknown/custom embedding models.
EMBEDDING_MAX_TOKENS_FALLBACK = 512

#: Fraction of the embedding window a summary may use, leaving room for any
#: task prefix/special tokens the embedder adds.
SUMMARY_EMBEDDING_TOKEN_RATIO = 0.8

#: Fraction of the embedding window a chunk may use. Slightly higher than
#: summaries because chunk overlap is expected to carry boundary context.
CHUNK_EMBEDDING_TOKEN_RATIO = 0.9

#: Default chunk target when DOC_CHUNK_TOKENS is 0. Large-window embedders still
#: get bounded chunks instead of 8k-token passages; explicit values override it.
#: The same target is used in keyword-only mode, without an embedder-window cap.
CHUNK_DEFAULT_TOKENS = 450

#: Base HuggingFace id for EmbeddingGemma 2 (single checkpoint, Apache-2.0,
#: gated: accept the license + `huggingface-cli login`). The :suffix form is
#: this app's convention to pick encoders in the EMBEDDING_MODEL dropdown.
EMBEDDINGGEMMA_MODEL_ID = "google/embeddinggemma-2"

#: variant -> (user label, config_kwargs for SentenceTransformer, params, use)
EMBEDDINGGEMMA_VARIANTS: dict[str, dict] = {
    "text-only": {
        "label": "Text & Code only",
        "config_kwargs": {"vision_config": None, "audio_config": None},
        "params": "270M",
        "use": "text/code retrieval, smallest RAM (~191MB quantized on-device)",
    },
    "text-vision": {
        "label": "Text + Vision (images & video)",
        "config_kwargs": {"audio_config": None},
        "params": "440M",
        "use": "photo/video search (+ text/code)",
    },
    "text-audio": {
        "label": "Text + Audio",
        "config_kwargs": {"vision_config": None},
        "params": "570M",
        "use": "voice-memo / speech search (+ text/code)",
    },
    "full": {
        "label": "Full Multimodal (all modalities)",
        "config_kwargs": {},
        "params": "740M",
        "use": "everything: text, code, images, video, audio (~567MB quantized)",
    },
}

#: Dropdown values (explicit :suffix so the saved .env is self-describing).
EMBEDDINGGEMMA_SPECS: list[str] = [
    "google/embeddinggemma-2:text-only",
    "google/embeddinggemma-2:text-vision",
    "google/embeddinggemma-2:text-audio",
    "google/embeddinggemma-2:full",
]


def is_embeddinggemma_spec(model: str) -> bool:
    """True for the bare id or any :variant suffixed form."""
    name = (model or "").strip()
    if name == EMBEDDINGGEMMA_MODEL_ID:
        return True
    return name.startswith(EMBEDDINGGEMMA_MODEL_ID + ":")


def embedding_max_input_tokens(model: str) -> int:
    """Best-known input window (tokens) for an embedding model.

    Unknown/custom models get a conservative fallback. This intentionally does
    not depend on ``EMBEDDING_DIMENSION``: MRL truncation changes vector size,
    not how much text the encoder can read.
    """
    name = (model or "").strip()
    if is_embeddinggemma_spec(name):
        # EmbeddingGemma 2 shares one 2K-token text encoder across variants.
        return 2048
    limit = KNOWN_EMBEDDING_MAX_TOKENS.get(name)
    if limit is not None:
        return limit
    limit = KNOWN_EMBEDDING_MAX_TOKENS.get(name.lower())
    if limit is not None:
        return limit
    return EMBEDDING_MAX_TOKENS_FALLBACK


def parse_embeddinggemma_spec(model: str) -> tuple[str, str, dict]:
    """(hf_id, variant, config_kwargs) for an EmbeddingGemma 2 spec.

    Bare ``google/embeddinggemma-2`` (copy-pasted from HF docs) means ``full``.
    Unknown suffixes fall back to ``full`` so a typo never silently drops to
    text-only.
    """
    name = (model or "").strip()
    if name == EMBEDDINGGEMMA_MODEL_ID:
        variant = "full"
    elif name.startswith(EMBEDDINGGEMMA_MODEL_ID + ":"):
        variant = name.split(":", 1)[1].strip().lower() or "full"
        if variant not in EMBEDDINGGEMMA_VARIANTS:
            variant = "full"
    else:
        raise ValueError(f"Not an EmbeddingGemma 2 spec: {model!r}")
    info = EMBEDDINGGEMMA_VARIANTS[variant]
    return EMBEDDINGGEMMA_MODEL_ID, variant, dict(info["config_kwargs"])


class RoleSettings(BaseModel):
    """One purpose (embeddings / vlm / llm) with its provider, model and credential.

    This is the single source of truth consumers use; they never read vendor keys
    or provider selectors directly.
    """

    purpose: str
    provider: str
    model: str
    api_key: str = ""
    base_url: str = ""


@lru_cache(maxsize=1)
def detect_cuda() -> bool:
    """Return True only when the local ML stack can actually use CUDA.

    When PyTorch is importable, trust its answer: CPU-only builds (including
    packaged desktop releases) must not be overridden by ``nvidia-smi``, or
    sentence-transformers/rerankers would try to load on CUDA with CPU-only
    torch. Fall back to ``nvidia-smi`` only when torch is unavailable.
    """
    try:
        import torch
    except Exception:
        pass
    else:
        try:
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    if shutil.which("nvidia-smi"):
        try:
            from multimodal_rag.utils.subproc import hidden_kwargs

            subprocess.run(
                ["nvidia-smi"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=True,
                **hidden_kwargs(),
            )
            return True
        except Exception:
            pass
    return False


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_env_files(),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    SYSTEM_MODE: SystemMode = SystemMode.MULTI_MODAL_RAG
    ACTIVE_DB_ENGINE: DBEngine | None = None
    # Desktop GUI color scheme (see gui/theme.py). Applied live by the GUI.
    GUI_THEME: GuiTheme = GuiTheme.GRAPHITE

    # ── Purpose-first roles (single source of truth) ──────────────────────
    # Each purpose has its own provider, model and key. Keys are blank by default
    # and intentionally per-purpose (a Google key is written for each role it serves).
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    # Embeddings
    EMBEDDING_PROVIDER: EmbeddingProvider = EmbeddingProvider.LOCAL
    EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"
    EMBEDDINGS_API_KEY: str = ""
    EMBEDDING_BASE_URL: str = ""
    EMBEDDING_DIMENSION: int = 768
    EMBEDDING_BATCH_SIZE: int = 64
    EMBEDDING_NORMALIZE: bool = True
    EMBEDDING_TASK_TYPE: str = "RETRIEVAL_DOCUMENT"
    EMBEDDING_MAX_RPM: int = 1000
    EMBEDDING_LOCAL_FALLBACK: bool = True
    EMBEDDING_INPUT_COST_PER_1M: float = 0.0
    EMBEDDING_OUTPUT_COST_PER_1M: float = 0.0

    # Vision (standalone image captions + video keyframe captions)
    VLM_PROVIDER: VLMProvider | None = None
    VLM_MODEL: str | None = None
    VLM_API_KEY: str = ""
    VLM_BASE_URL: str = ""
    VLM_FALLBACK_PROVIDER: VLMProvider = VLMProvider.OLLAMA
    VLM_FALLBACK_MODEL: str = "qwen3.5:4b"
    VLM_CPU_FALLBACK_MODEL: str = "HuggingFaceTB/SmolVLM-256M-Instruct"
    VLM_ENABLE_LOCAL_FALLBACK: bool = True
    VLM_ALLOW_CPU_FALLBACK: bool = False
    # Legacy fallback used when VLM_PROVIDER=OLLAMA and VLM_MODEL is blank.
    # Kept for existing .env compatibility; pull it in Ollama first.
    VLM_LOCAL_MODEL: str = "qwen3.5:4b"
    VLM_INPUT_COST_PER_1M: float = 0.0
    VLM_OUTPUT_COST_PER_1M: float = 0.0

    # Text (per-file summaries + synthesized answers)
    LLM_PROVIDER: LLMProvider | None = None
    LLM_MODEL: str | None = None
    LLM_API_KEY: str = ""
    LLM_BASE_URL: str = ""
    # Legacy fallback used when LLM_PROVIDER=OLLAMA and LLM_MODEL is blank.
    # Kept for existing .env compatibility; pull it in Ollama first.
    LLM_LOCAL_MODEL: str = "granite4.2:3b"
    LLM_INPUT_COST_PER_1M: float = 0.0
    LLM_OUTPUT_COST_PER_1M: float = 0.0
    # Sampling temperature for synthesized RAG answers (cited QA over retrieved
    # context). 0.0 = deterministic verdicts (same evidence, same answer);
    # raise toward 1.0 only for more varied prose. Summaries and VLM captions
    # keep vendor defaults. Range is capped at 1.0: portable across all five
    # text providers (Anthropic rejects >1.0).
    LLM_TEMPERATURE: float = 0.0

    # ── Deprecated provider-centric names (fallbacks; prefer the role fields) ──
    DEEPSEEK_API_KEY: str = ""
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
    GOOGLE_API_KEY: str = ""
    # Shared Google endpoint used by any Google/Gemini role when its own base URL is blank.
    # Blank = SDK default (also https://generativelanguage.googleapis.com).
    GOOGLE_BASE_URL: str = ""
    TEXT_LLM_PROVIDER: LLMProvider = LLMProvider.DEEPSEEK
    TEXT_LLM_MODEL: str = "deepseek-chat"
    VISION_LLM_PROVIDER: VLMProvider = VLMProvider.GEMINI
    VISION_LLM_MODEL: str = "gemini-3.8-flash"
    # Vendor endpoints + default models for the newer providers. Purpose-scoped
    # LLM_*/VLM_* keys and models take precedence when set; check each vendor's
    # docs for current model names (old ones get retired).
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_MODEL: str = "gpt-4o-mini"
    ANTHROPIC_BASE_URL: str = "https://api.anthropic.com"
    ANTHROPIC_MODEL: str = "claude-3-5-sonnet-latest"
    XAI_BASE_URL: str = "https://api.x.ai/v1"
    XAI_MODEL: str = "grok-3-mini"

    RERANKER_PROVIDER: RerankerProvider = RerankerProvider.LOCAL
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANKER_TOP_N: int = 15
    RERANKER_ALLOW_CPU: bool = True

    SEARCH_TOP_K: int = 10
    # How many retrieved passages are sent to the text LLM for the optional
    # cited answer. 0 = all retrieved results. Retrieval top-k stays independent.
    ANSWER_TOP_K: int = 3
    # Hard character budget for the assembled answer context. Chunks are
    # truncated and the lowest-ranked sources are dropped to fit, so an
    # oversized passage can never push the question/instructions out of the
    # model window.
    ANSWER_MAX_CONTEXT_CHARS: int = 24000
    SEARCH_MODE: SearchMode = SearchMode.AUTO
    # LOCAL = edit-distance correction against indexed vocabulary (default, free).
    # LLM = one text-LLM query rewrite per search; OFF disables correction.
    TYPO_CORRECTION: TypoCorrectionMode = TypoCorrectionMode.LOCAL
    # Keyword-only mode query expansion. OFF keeps exact terms (best for names,
    # IDs, and codes). CORPUS uses pseudo-relevance feedback from the top lexical
    # hits. SYNONYMS uses the bundled WordNet-derived synonym map. CORPUS+SYNONYMS
    # combines both. Nothing is downloaded at runtime.
    # When this is not set explicitly, keyword-only/auto-no-embedder searches
    # default to CORPUS (see _default_keyword_expansion).
    KEYWORD_EXPANSION: KeywordExpansion = KeywordExpansion.OFF
    KEYWORD_EXPANSION_TERMS: int = 3
    HYBRID_RRF_K: int = 60
    # Relative RRF weight of the document-summary vector leg. Chunks and
    # lexical hits use 1.0, so summaries no longer receive three votes for the
    # same record; lower this (e.g. 0.5) to favour passage-level matches.
    HYBRID_SUMMARY_WEIGHT: float = 1.0
    ENABLE_DOCUMENT_SUMMARIES: bool = True
    SUMMARY_PROVIDER: SummaryProvider = SummaryProvider.LOCAL
    SUMMARY_ALGORITHM: SummaryAlgorithm = SummaryAlgorithm.SEMANTIC_LEXRANK
    SUMMARY_SEMANTIC_UNIT: SummarySemanticUnit = SummarySemanticUnit.CHUNK
    SUMMARY_TARGET_WORDS: int = 120
    SUMMARY_OUTPUT_MAX_CHARS: int = 900
    SUMMARY_MAX_CHARS: int = 4000
    SUMMARY_LOCAL_MAX_CHARS: int = 30000
    SUMMARY_MAX_CHUNKS: int = 400
    SUMMARY_MAX_SENTENCES: int = 400
    SUMMARY_MMR_LAMBDA: float = 0.7
    SUMMARY_SIMILARITY_THRESHOLD: float = 0.10
    SUMMARY_LANGUAGE: str = "english"
    SUMMARY_INCLUDE_IMAGES: bool = True
    SUMMARY_FALLBACK_TO_LLM: bool = False

    HARDWARE_DEVICE: HardwareDevice = HardwareDevice.AUTO

    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = ""
    POSTGRES_DB: str = "rag_db"
    # Optional full-DSN override (managed DBs, sockets, extra query params).
    # Blank (default) = built from the components above.
    POSTGRES_URL: str = ""

    @property
    def postgres_dsn(self) -> str:
        """Effective Postgres DSN: explicit URL, else built from components."""
        if self.POSTGRES_URL.strip():
            return self.POSTGRES_URL.strip()
        from urllib.parse import quote

        user = quote(self.POSTGRES_USER, safe="")
        password = quote(self.POSTGRES_PASSWORD, safe="")
        return (
            f"postgresql://{user}:{password}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    @property
    def postgres_dsn_sanitized(self) -> str:
        """Effective DSN with the password masked (safe to store/log)."""
        from urllib.parse import urlparse, urlunparse

        parts = urlparse(self.postgres_dsn)
        userinfo, _, hostinfo = parts.netloc.rpartition("@")
        if not userinfo:
            return self.postgres_dsn
        user, _, _ = userinfo.partition(":")
        masked = f"{user}:***@{hostinfo}" if hostinfo else f"{user}:***"
        return urlunparse(parts._replace(netloc=masked))
    LANCEDB_DIR: str = "./data/lancedb_lakehouse"
    DB_TABLE_NAME: str = "chunks"
    LANCEDB_INDEX_TYPE: LanceIndexType = LanceIndexType.IVF_FLAT
    LANCEDB_NUM_PARTITIONS: int = 256

    DOC_USE_OCR: bool = True
    # Word caps retained for backward compatibility. Token-aware chunking
    # additionally enforces the embedding model's input window.
    DOC_CHUNK_SIZE: int = 800
    DOC_CHUNK_OVERLAP: int = 100
    # 0 = CHUNK_DEFAULT_TOKENS (450); capped by window * CHUNK_EMBEDDING_TOKEN_RATIO
    # only when embeddings are enabled. Explicit values are clamped only in that mode.
    DOC_CHUNK_TOKENS: int = 0
    DOC_CHUNK_OVERLAP_TOKENS: int = 0

    MM_FRAME_STRATEGY: FrameStrategy = FrameStrategy.HYBRID
    MM_FRAME_SAMPLING_FPS: int = 2
    MM_SCENE_THRESHOLD: float = 0.30
    MM_SCENE_MIN_INTERVAL_SEC: float = 2.0
    MM_MAX_KEYFRAMES_PER_MIN: int = 30
    MM_DEDUP_HASH_THRESHOLD: int = 6
    MM_RESIZE_FRAME: bool = True
    MM_TARGET_HEIGHT: int = 360
    MM_JPEG_QUALITY: int = 80

    VLM_BATCH_SIZE: int = 8
    VLM_MAX_RPM: int = 15
    VLM_MAX_RPD: int = 1500
    VLM_RETRY_MAX: int = 5
    VLM_BACKOFF_BASE: float = 2.0
    ENABLE_CACHE: bool = True
    VLM_CACHE_DIR: str = "./data/vlm_cache"

    DATA_DIR: str = "./data"
    INBOX_DIR: str = "./data/inbox"
    PROCESSING_DIR: str = "./data/processing"
    PROCESSED_DIR: str = "./data/processed"
    FAILED_DIR: str = "./data/failed"
    # Ingest queue/state database. Default = ./data/state.db under the app root
    # (self-contained: one queue per app folder, travels with a portable build).
    # Leave BLANK ("") to instead key one per-user file by the active vector
    # store (Postgres DSN+table, or LanceDB dir+table), so several app folders
    # pointing at the same DB share one record set. Relative paths resolve
    # against the app root.
    STATE_DB_PATH: str = "./data/state.db"
    INGESTION_MODE: IngestionMode = IngestionMode.WATCH
    WATCH_POLL_INTERVAL_SEC: float = 5.0
    FILE_STABLE_SECONDS: float = 15.0
    WORKER_COUNT: int = 2
    MAX_INGEST_RETRIES: int = 3
    INGEST_IGNORE_EXTENSIONS: str = ".part,.crdownload,.tmp,.swp,.lock"

    WHISPER_MODEL_SIZE: str = "base"
    WHISPER_DEVICE: str = "auto"
    WHISPER_COMPUTE_TYPE: str = "auto"
    WHISPER_LANGUAGE: str | None = None
    # Cap transcript chunks by audio duration as well as token/word budget.
    WHISPER_CHUNK_MAX_SECONDS: float = 10.0

    DEEPSEEK_INPUT_COST_PER_1M: float = 0.27
    DEEPSEEK_OUTPUT_COST_PER_1M: float = 1.10
    GEMINI_INPUT_COST_PER_1M: float = 0.0
    GEMINI_OUTPUT_COST_PER_1M: float = 0.0
    # Per-model token rates in USD per 1M tokens (JSON in .env), e.g.
    # MODEL_TOKEN_RATES={"gemini-3.8-flash": {"input": 0.075, "output": 0.30}}
    # A ["in", "out"] list per model is accepted as shorthand. These take
    # precedence over the provider-level rates above; models with neither show
    # "rate missing" (local Ollama models show "local" instead).
    MODEL_TOKEN_RATES: dict = {}

    @field_validator("ACTIVE_DB_ENGINE", "VLM_PROVIDER", "LLM_PROVIDER", mode="before")
    @classmethod
    def _blank_enum_is_none(cls, value):
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("KEYWORD_EXPANSION", mode="before")
    @classmethod
    def _legacy_expansion_is_corpus(cls, value):
        # The removed WordNet mode required a large external corpus. Keep old
        # .env files working by mapping that retired value to CORPUS expansion.
        if isinstance(value, str) and value.strip().upper() == "WORDNET":
            return "CORPUS"
        return value

    @field_validator(
        "VLM_PROVIDER",
        "LLM_PROVIDER",
        "VLM_FALLBACK_PROVIDER",
        "TEXT_LLM_PROVIDER",
        "VISION_LLM_PROVIDER",
        mode="before",
    )
    @classmethod
    def _legacy_local_provider_is_ollama(cls, value):
        # LOCAL was a duplicate alias for OLLAMA. Normalize old .env files so
        # they keep working while the UI only exposes OLLAMA.
        if isinstance(value, str) and value.strip().upper() == "LOCAL":
            return "OLLAMA"
        return value

    @field_validator(
        "SYSTEM_MODE",
        "ACTIVE_DB_ENGINE",
        "EMBEDDING_PROVIDER",
        "VLM_PROVIDER",
        "LLM_PROVIDER",
        "VLM_FALLBACK_PROVIDER",
        "RERANKER_PROVIDER",
        "TEXT_LLM_PROVIDER",
        "VISION_LLM_PROVIDER",
        "MM_FRAME_STRATEGY",
        "LANCEDB_INDEX_TYPE",
        "SUMMARY_PROVIDER",
        "SUMMARY_ALGORITHM",
        "SUMMARY_SEMANTIC_UNIT",
        "TYPO_CORRECTION",
        "KEYWORD_EXPANSION",
        mode="before",
    )
    @classmethod
    def _enum_values_are_case_insensitive(cls, value):
        # All of these enums use UPPER_CASE values; accept any casing from .env
        # (e.g. "LanceDB", "postgres") instead of failing startup with a
        # ValidationError.
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("SEARCH_MODE", "INGESTION_MODE", "HARDWARE_DEVICE", mode="before")
    @classmethod
    def _lower_enums_are_case_insensitive(cls, value):
        # These enums use lower_case values; accept any casing from .env
        # (e.g. "HYBRID", "Hybrid") instead of failing startup with a
        # ValidationError. The GUI saves lowercase, so a round-trip stays stable.
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("GUI_THEME", mode="before")
    @classmethod
    def _gui_theme_is_case_insensitive(cls, value):
        # GuiTheme uses Title-Case values ("Midnight", ...); accept any casing
        # from a hand-edited .env and map back to the canonical spelling so
        # the settings dialog dropdown (exact-match) stays in sync.
        if isinstance(value, str):
            normalized = value.strip().lower()
            for member in GuiTheme:
                if member.value.lower() == normalized:
                    return member.value
        return value

    @field_validator("MODEL_TOKEN_RATES", mode="before")
    @classmethod
    def _parse_model_rates(cls, value):
        import json

        if value is None or value == "":
            return {}
        if isinstance(value, str):
            value = json.loads(value) if value.strip() else {}
        normalized: dict[str, dict[str, float]] = {}
        for model, rates in (value or {}).items():
            if isinstance(rates, (list, tuple)) and len(rates) == 2:
                normalized[str(model)] = {"input": float(rates[0]), "output": float(rates[1])}
            elif isinstance(rates, dict):
                normalized[str(model)] = {
                    "input": float(rates.get("input", 0.0)),
                    "output": float(rates.get("output", 0.0)),
                }
        return normalized

    @field_validator("DB_TABLE_NAME")
    @classmethod
    def _valid_table_name(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value or ""):
            raise ValueError(
                "DB_TABLE_NAME must be a simple SQL identifier "
                "(letters, digits, underscore; cannot start with a digit)."
            )
        return value

    @field_validator("LLM_TEMPERATURE")
    @classmethod
    def _valid_temperature(cls, value: float) -> float:
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(
                "LLM_TEMPERATURE must be between 0.0 (deterministic) and 1.0 "
                "(1.0 is the highest value every text provider accepts)."
            )
        return value

    @field_validator(
        "DOC_CHUNK_SIZE",
        "DOC_CHUNK_OVERLAP",
        "DOC_CHUNK_TOKENS",
        "DOC_CHUNK_OVERLAP_TOKENS",
    )
    @classmethod
    def _valid_chunk_limits(cls, value: int) -> int:
        if int(value) < 0:
            raise ValueError("Chunk size, token budget, and overlap must be non-negative.")
        return value

    @field_validator("ANSWER_TOP_K")
    @classmethod
    def _valid_answer_top_k(cls, value: int) -> int:
        if int(value) < 0:
            raise ValueError("ANSWER_TOP_K must be non-negative (0 = all results).")
        return value

    @field_validator("ANSWER_MAX_CONTEXT_CHARS")
    @classmethod
    def _valid_answer_context_chars(cls, value: int) -> int:
        if int(value) < 1000:
            raise ValueError("ANSWER_MAX_CONTEXT_CHARS must be at least 1000.")
        return value

    @field_validator("HYBRID_SUMMARY_WEIGHT")
    @classmethod
    def _valid_summary_weight(cls, value: float) -> float:
        if not 0.0 <= float(value) <= 10.0:
            raise ValueError("HYBRID_SUMMARY_WEIGHT must be between 0 and 10.")
        return value

    @field_validator("SUMMARY_TARGET_WORDS")
    @classmethod
    def _valid_summary_target_words(cls, value: int) -> int:
        if not 20 <= int(value) <= 1000:
            raise ValueError("SUMMARY_TARGET_WORDS must be between 20 and 1000.")
        return value

    @field_validator("SUMMARY_OUTPUT_MAX_CHARS")
    @classmethod
    def _valid_summary_output_chars(cls, value: int) -> int:
        if not 200 <= int(value) <= 10000:
            raise ValueError("SUMMARY_OUTPUT_MAX_CHARS must be between 200 and 10000.")
        return value

    @field_validator("SUMMARY_MAX_CHARS", "SUMMARY_LOCAL_MAX_CHARS")
    @classmethod
    def _valid_summary_input_chars(cls, value: int) -> int:
        if int(value) < 200:
            raise ValueError("Summary input character limits must be at least 200.")
        return value

    @field_validator("SUMMARY_MAX_CHUNKS")
    @classmethod
    def _valid_summary_max_chunks(cls, value: int) -> int:
        if not 8 <= int(value) <= 2000:
            raise ValueError("SUMMARY_MAX_CHUNKS must be between 8 and 2000.")
        return value

    @field_validator("SUMMARY_MAX_SENTENCES")
    @classmethod
    def _valid_summary_max_sentences(cls, value: int) -> int:
        if not 20 <= int(value) <= 2000:
            raise ValueError("SUMMARY_MAX_SENTENCES must be between 20 and 2000.")
        return value

    @field_validator("SUMMARY_MMR_LAMBDA", "SUMMARY_SIMILARITY_THRESHOLD")
    @classmethod
    def _valid_summary_ratio(cls, value: float) -> float:
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError("Summary MMR lambda and similarity threshold must be in [0, 1].")
        return value

    @model_validator(mode="before")
    @classmethod
    def _blank_strings_use_defaults(cls, data):
        # A blank "KEY=" in .env (left by hand-editing or the Settings dialog)
        # must fall back to the default, not crash float/bool/int parsing and
        # kill startup with no recovery path in the GUI.
        if isinstance(data, dict):
            return {
                key: value
                for key, value in data.items()
                if not (isinstance(value, str) and value.strip() == "")
            }
        return data

    @model_validator(mode="after")
    def _resolve_engine(self) -> "Settings":
        # SYSTEM_MODE controls content policy only. Storage defaults to LanceDB
        # (embedded, no server) for every mode; an explicit ACTIVE_DB_ENGINE wins.
        if self.ACTIVE_DB_ENGINE is None:
            self.ACTIVE_DB_ENGINE = DEFAULT_DB_ENGINE
        elif self.ACTIVE_DB_ENGINE != DEFAULT_DB_ENGINE:
            logger.warning(
                "ACTIVE_DB_ENGINE=%s overrides the default engine (%s).",
                self.ACTIVE_DB_ENGINE.value,
                DEFAULT_DB_ENGINE.value,
            )
        return self

    @model_validator(mode="after")
    def _require_postgres_credentials(self) -> Settings:
        """Require a Postgres password only when Postgres is the active engine.

        LanceDB users are unaffected. A full POSTGRES_URL (managed DB, socket,
        or otherwise) carries its own credentials, so only component-built DSNs
        need the local password. Any non-empty password is accepted: the app
        connects to an existing Postgres server and must not reject credentials
        that server actually uses. There is no insecure default in compose.
        """
        if self.ACTIVE_DB_ENGINE is not DBEngine.POSTGRES:
            return self
        if self.POSTGRES_URL.strip():
            return self
        if not self.POSTGRES_PASSWORD.strip():
            raise ValueError(
                "Postgres is selected, but POSTGRES_PASSWORD is empty. "
                "Enter the password for your Postgres server in Settings → "
                "Postgres (or set a full POSTGRES_URL). If you use the bundled "
                "Docker Compose file, use the same value as POSTGRES_PASSWORD "
                "in .env."
            )
        return self

    @model_validator(mode="after")
    def _default_keyword_expansion(self) -> "Settings":
        # An explicitly configured value always wins (so exact-name searches can
        # keep OFF). Otherwise keyword-only retrieval benefits from the cheap
        # corpus expansion instead of silently disabling it for most users.
        if "KEYWORD_EXPANSION" in self.model_fields_set:
            return self
        if (
            self.SEARCH_MODE is SearchMode.KEYWORD
            or self.EMBEDDING_PROVIDER is EmbeddingProvider.NONE
        ):
            self.KEYWORD_EXPANSION = KeywordExpansion.CORPUS
        return self

    @model_validator(mode="after")
    def _validate_embedding_dim(self) -> "Settings":
        if self.EMBEDDING_PROVIDER is EmbeddingProvider.NONE:
            # No vectors are produced or queried; a stale dimension from a
            # previous model must not rewrite EMBEDDING_DIMENSION at startup.
            return self
        valid = KNOWN_EMBEDDING_DIMS.get(self.EMBEDDING_MODEL)
        if valid is None or self.EMBEDDING_DIMENSION in valid:
            return self
        if len(valid) == 1:
            # Model dictates exactly one dimension (e.g. MiniLM/bge-small = 384):
            # snap to it so a GUI-only setup works without editing .env.
            chosen = next(iter(valid))
            logger.warning(
                "EMBEDDING_DIMENSION=%d invalid for EMBEDDING_MODEL=%s; using %d",
                self.EMBEDDING_DIMENSION,
                self.EMBEDDING_MODEL,
                chosen,
            )
            self.EMBEDDING_DIMENSION = chosen
            return self
        if 768 in valid:
            # Multi-dimension models (Gemini, EmbeddingGemma 2 MRL): a leftover
            # dim from a previous model (e.g. 384 from MiniLM) is almost never
            # what the user wants — snap to the native 768 instead of killing
            # startup. An explicit 128/256/512 (MRL truncation) is kept as-is
            # by the check above.
            logger.warning(
                "EMBEDDING_DIMENSION=%d invalid for EMBEDDING_MODEL=%s; using 768",
                self.EMBEDDING_DIMENSION,
                self.EMBEDDING_MODEL,
            )
            self.EMBEDDING_DIMENSION = 768
            return self
        raise ValueError(
            f"EMBEDDING_DIMENSION={self.EMBEDDING_DIMENSION} invalid for "
            f"EMBEDDING_MODEL={self.EMBEDDING_MODEL} (valid: {sorted(valid)})."
        )

    @model_validator(mode="after")
    def _resolve_relative_paths(self) -> "Settings":
        for name in (
            "DATA_DIR",
            "INBOX_DIR",
            "PROCESSING_DIR",
            "PROCESSED_DIR",
            "FAILED_DIR",
            "VLM_CACHE_DIR",
            "LANCEDB_DIR",
        ):
            value = getattr(self, name)
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = APP_ROOT / path
            setattr(self, name, str(path.resolve()))
        # Ingest state follows the vector store identity (see _default_state_db_path),
        # not the launch folder, so every entry point sees the same records.
        if not self.STATE_DB_PATH.strip():
            self.STATE_DB_PATH = str(self._default_state_db_path())
        else:
            path = Path(self.STATE_DB_PATH).expanduser()
            if not path.is_absolute():
                path = APP_ROOT / path
            self.STATE_DB_PATH = str(path.resolve())
        return self

    def _default_state_db_path(self) -> Path:
        """Per-user state.db keyed by the active vector store's identity."""
        import hashlib
        import os

        base_env = os.environ.get("MRAG_HOME")
        base = Path(base_env).expanduser() if base_env else Path.home() / ".multimodal_rag"
        if self.ACTIVE_DB_ENGINE is DBEngine.POSTGRES:
            identity = f"POSTGRES|{self.postgres_dsn_sanitized}|{self.DB_TABLE_NAME}"
        else:
            identity = f"LANCEDB|{self.LANCEDB_DIR}|{self.DB_TABLE_NAME}"
        key = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:16]
        return base / "state" / f"state_{key}.db"

    @property
    def app_root(self) -> Path:
        return APP_ROOT

    @property
    def embedding_role(self) -> RoleSettings:
        provider = self.EMBEDDING_PROVIDER.value
        if provider == "GOOGLE":
            base_url = self.EMBEDDING_BASE_URL or self.GOOGLE_BASE_URL
        else:
            base_url = self.EMBEDDING_BASE_URL
        return RoleSettings(
            purpose="embeddings",
            provider=provider,
            model=self.EMBEDDING_MODEL,
            api_key=self.EMBEDDINGS_API_KEY
            or (self.GOOGLE_API_KEY if provider == "GOOGLE" else ""),
            base_url=base_url,
        )

    def _vendor_default(self, provider: str) -> tuple[str, str]:
        """(default model, default base URL) for the newer API vendors."""
        if provider == "OPENAI":
            return self.OPENAI_MODEL, self.OPENAI_BASE_URL
        if provider == "ANTHROPIC":
            return self.ANTHROPIC_MODEL, self.ANTHROPIC_BASE_URL
        if provider == "XAI":
            return self.XAI_MODEL, self.XAI_BASE_URL
        raise ValueError(f"No vendor default for provider {provider!r}")

    @property
    def vlm_role(self) -> RoleSettings:
        provider = (self.VLM_PROVIDER or self.VISION_LLM_PROVIDER).value
        model = self.VLM_MODEL or self.VISION_LLM_MODEL
        if provider == "GEMINI":
            base_url = self.VLM_BASE_URL or self.GOOGLE_BASE_URL
        elif provider == "OLLAMA":
            model = self.VLM_MODEL or self.VLM_LOCAL_MODEL
            base_url = self.VLM_BASE_URL or self.OLLAMA_BASE_URL
        elif provider in ("OPENAI", "ANTHROPIC", "XAI"):
            default_model, default_url = self._vendor_default(provider)
            model = self.VLM_MODEL or default_model
            base_url = self.VLM_BASE_URL or default_url
        elif provider == "DEEPSEEK":
            model = self.VLM_MODEL or "deepseek-flash"
            base_url = self.VLM_BASE_URL or "https://api.deepseek.com"
        else:
            base_url = self.VLM_BASE_URL
        return RoleSettings(
            purpose="vlm",
            provider=provider,
            model=model,
            api_key=self.VLM_API_KEY or (self.GOOGLE_API_KEY if provider == "GEMINI" else ""),
            base_url=base_url,
        )

    @property
    def llm_role(self) -> RoleSettings:
        provider = (self.LLM_PROVIDER or self.TEXT_LLM_PROVIDER).value
        if provider == "GEMINI":
            # Use a Gemini model even if a leftover non-Gemini model name is configured.
            if self.LLM_MODEL and "gemini" in self.LLM_MODEL.lower():
                model = self.LLM_MODEL
            elif "gemini" in (self.TEXT_LLM_MODEL or "").lower():
                model = self.TEXT_LLM_MODEL
            else:
                model = self.VLM_MODEL or self.VISION_LLM_MODEL
        elif provider in ("OPENAI", "ANTHROPIC", "XAI"):
            default_model, _ = self._vendor_default(provider)
            model = self.LLM_MODEL or default_model
        elif provider == "OLLAMA":
            model = self.LLM_MODEL or self.LLM_LOCAL_MODEL
        else:
            model = self.LLM_MODEL or self.TEXT_LLM_MODEL
        if provider == "DEEPSEEK":
            api_key = self.LLM_API_KEY or self.DEEPSEEK_API_KEY
            base_url = self.LLM_BASE_URL or self.DEEPSEEK_BASE_URL
        elif provider == "GEMINI":
            api_key = self.LLM_API_KEY or self.GOOGLE_API_KEY
            base_url = self.LLM_BASE_URL or self.GOOGLE_BASE_URL
        elif provider in ("OPENAI", "ANTHROPIC", "XAI"):
            _, default_url = self._vendor_default(provider)
            api_key = self.LLM_API_KEY
            base_url = self.LLM_BASE_URL or default_url
        else:  # OLLAMA
            api_key = self.LLM_API_KEY
            base_url = self.LLM_BASE_URL or self.OLLAMA_BASE_URL
        return RoleSettings(
            purpose="llm", provider=provider, model=model, api_key=api_key, base_url=base_url
        )

    # Deprecated convenience views (prefer the *_role objects).
    @property
    def text_llm_api_key(self) -> str:
        return self.llm_role.api_key

    @property
    def vision_llm_api_key(self) -> str:
        return self.vlm_role.api_key

    @property
    def embedding_api_key(self) -> str:
        return self.embedding_role.api_key

    @property
    def text_model(self) -> str:
        return self.llm_role.model

    def cost_for(
        self,
        model: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        purpose: str = "",
    ) -> tuple[float, str]:
        """(cost_usd, status) for one call; status is rated/local/missing.

        Rate precedence: per-model MODEL_TOKEN_RATES → per-purpose
        VLM/LLM/EMBEDDING_*_COST_PER_1M → legacy provider DEEPSEEK_*/GEMINI_*.
        """
        from multimodal_rag.utils.token_tracker import compute_model_cost

        return compute_model_cost(
            self.MODEL_TOKEN_RATES,
            {
                "DEEPSEEK": (self.DEEPSEEK_INPUT_COST_PER_1M, self.DEEPSEEK_OUTPUT_COST_PER_1M),
                "GEMINI": (self.GEMINI_INPUT_COST_PER_1M, self.GEMINI_OUTPUT_COST_PER_1M),
            },
            model,
            provider,
            prompt_tokens,
            completion_tokens,
            purpose=purpose,
            purpose_rates={
                "vlm": (self.VLM_INPUT_COST_PER_1M, self.VLM_OUTPUT_COST_PER_1M),
                "llm": (self.LLM_INPUT_COST_PER_1M, self.LLM_OUTPUT_COST_PER_1M),
                "embedding": (
                    self.EMBEDDING_INPUT_COST_PER_1M,
                    self.EMBEDDING_OUTPUT_COST_PER_1M,
                ),
            },
        )

    @property
    def has_cuda(self) -> bool:
        if self.HARDWARE_DEVICE is HardwareDevice.CPU:
            return False
        return detect_cuda()

    @property
    def device(self) -> str:
        if self.HARDWARE_DEVICE is HardwareDevice.CUDA and not detect_cuda():
            return "cpu"
        return "cuda" if self.has_cuda else "cpu"

    @property
    def summary_uses_local(self) -> bool:
        return self.SUMMARY_PROVIDER in (SummaryProvider.LOCAL, SummaryProvider.AUTO)

    @property
    def summary_needs_llm(self) -> bool:
        return (
            self.SUMMARY_PROVIDER in (SummaryProvider.LLM, SummaryProvider.AUTO)
            or self.SUMMARY_FALLBACK_TO_LLM
        )

    @property
    def is_doc_only(self) -> bool:
        return self.SYSTEM_MODE is SystemMode.DOC_ONLY_RAG

    @property
    def is_multimodal(self) -> bool:
        return self.SYSTEM_MODE is SystemMode.MULTI_MODAL_RAG

    def allows_kind(self, kind: str) -> bool:
        """Content policy. DOC_ONLY_RAG ingests documents + images only;
        MULTI_MODAL_RAG adds time-based media (audio + video)."""
        if not self.is_doc_only:
            return True
        return kind in ("document", "image")

    @property
    def vlm_batching_enabled(self) -> bool:
        return self.VISION_LLM_PROVIDER is not VLMProvider.NONE and self.VLM_BATCH_SIZE > 1

    @property
    def vlm_local_fallback_enabled(self) -> bool:
        if not self.VLM_ENABLE_LOCAL_FALLBACK:
            return False
        if self.VLM_FALLBACK_PROVIDER is VLMProvider.NONE:
            return False
        return self.has_cuda or self.VLM_ALLOW_CPU_FALLBACK

    @property
    def vlm_local_fallback_model(self) -> str | None:
        if not self.vlm_local_fallback_enabled:
            return None
        if self.has_cuda:
            return self.VLM_FALLBACK_MODEL
        return self.VLM_CPU_FALLBACK_MODEL

    @property
    def embeddings_local_enabled(self) -> bool:
        if self.EMBEDDING_PROVIDER is EmbeddingProvider.NONE:
            return False
        if self.EMBEDDING_PROVIDER is EmbeddingProvider.LOCAL:
            return True
        return self.EMBEDDING_LOCAL_FALLBACK and self.has_cuda

    @property
    def reranker_local_enabled(self) -> bool:
        if self.RERANKER_PROVIDER is not RerankerProvider.LOCAL:
            return False
        return self.has_cuda or self.RERANKER_ALLOW_CPU

    @property
    def active_reranker(self) -> str:
        if self.RERANKER_PROVIDER is RerankerProvider.NONE:
            return "NONE"
        if not self.reranker_local_enabled:
            return "NONE"
        return self.RERANKER_PROVIDER.value

    @property
    def whisper_device(self) -> str:
        if self.WHISPER_DEVICE != "auto":
            return self.WHISPER_DEVICE
        return "cuda" if self.has_cuda else "cpu"

    @property
    def whisper_compute_type(self) -> str:
        if self.WHISPER_COMPUTE_TYPE != "auto":
            return self.WHISPER_COMPUTE_TYPE
        return "float16" if self.whisper_device == "cuda" else "int8"

    @property
    def ingest_ignore_extensions(self) -> set[str]:
        return {
            ext.strip().lower()
            for ext in self.INGEST_IGNORE_EXTENSIONS.split(",")
            if ext.strip()
        }

    def ensure_data_dirs(self) -> None:
        import os

        for directory in (
            self.DATA_DIR,
            self.INBOX_DIR,
            self.PROCESSING_DIR,
            self.PROCESSED_DIR,
            self.FAILED_DIR,
            self.VLM_CACHE_DIR,
            self.LANCEDB_DIR,
        ):
            path = Path(directory)
            path.mkdir(parents=True, exist_ok=True)
            # Indexed documents and caches are private by default. chmod is a
            # no-op/unsupported on some Windows mounts, so never fail startup.
            try:
                os.chmod(path, 0o700)
            except OSError:
                pass


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
