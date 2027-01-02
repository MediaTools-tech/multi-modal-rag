# Multi-Engine Hybrid RAG

<p align="center">
  <img src="images/screenshot.jpg" alt="Multi-Engine Hybrid RAG desktop app — cited answers with source preview" width="900">
</p>

A CPU-friendly, free-tier-first RAG framework that toggles between:

- **DOC_ONLY_RAG** — document-only content policy (documents + images; audio/video skipped).
- **MULTI_MODAL_RAG** — full content policy (documents, images, audio transcripts, video keyframes).

Both content policies use embedded LanceDB by default; set `ACTIVE_DB_ENGINE=POSTGRES` for pgvector.

Retrieval is **summary-aware hybrid**: vector + corpus-wide lexical + per-file summary
rankings fused with Reciprocal Rank Fusion (RRF), with an optional CPU-friendly
cross-encoder re-ranker.

## Requirements & constraints (read first)

- **Python >= 3.11** (3.12 recommended) — not required for the packaged Windows/Linux desktop
  builds; required for the pip and Docker options.
- **AVX2 CPU required for LanceDB — the default engine for both content policies.** Older CPUs may
  lack AVX2 support. Without AVX2, `pylance` aborts with `Illegal instruction` (a native crash,
  not a catchable Python error).
  On such hosts set `ACTIVE_DB_ENGINE=POSTGRES` (needs Postgres).
- **Engine and content mode are independent.** `ACTIVE_DB_ENGINE` (storage) and `SYSTEM_MODE`
  (content policy) are orthogonal — **Postgres + pgvector can hold multimodal content too**;
  it just needs pgvector installed. LanceDB is the default because it is embedded (no server,
  no Docker). Postgres is only needed when you choose `ACTIVE_DB_ENGINE=POSTGRES`.
- **No API key is required for embeddings or file summaries.** `EMBEDDING_PROVIDER=LOCAL` runs on
  CPU (downloads once); `BAAI/bge-small-en-v1.5` (384-d) is the recommended small/fast choice,
  while `.env.example` defaults to the larger `BAAI/bge-base-en-v1.5` (768-d).
  `SUMMARY_PROVIDER=LOCAL` builds summaries with semantic LexRank over the chunk vectors that
  ingestion already computed. For cited answers and image/video captions, the **minimum cloud
  setup is one Google AI Studio key** (`VLM_API_KEY` and `LLM_API_KEY`; legacy
  `GOOGLE_API_KEY` works as a fallback). Users with capable hardware can run **everything
  locally** (Ollama + local embeddings) with no cloud key at all.
- **Internet on first run.** Local embeddings, the re-ranker, and Docling/Whisper models are
  downloaded from the Hugging Face Hub the first time they are used. Once cached, they load
  with `local_files_only=True`, so startup does not check the Hub for changed weights. For
  gated/private models set `HF_TOKEN` in the process environment or run `hf auth login`;
  public models need neither.
- **`ffmpeg` is optional** — needed only to extract the audio track from **video** files. The
  desktop app offers to download a static ffmpeg on first launch; otherwise install it on
  `PATH`. Documents and audio-only files work without it.
- **Disk space:** the portable desktop builds are ~1.5 GB extracted; models add a few hundred MB.
- **The Windows `.exe` is unsigned** → expect SmartScreen / antivirus warnings. The Linux binary
  is also unsigned.
- **CPU-first, no GPU required.** Official desktop releases bundle CPU-only PyTorch, so they run
  on CPU even on GPU machines. Pip installs auto-detect a GPU when a CUDA PyTorch wheel is
  installed. To build a CUDA-enabled executable from source, see
  [Build a GPU-enabled desktop executable](docs/USER_GUIDE.md#build-a-gpu-enabled-desktop-executable).
- **The desktop GUI needs a display** (Windows/macOS/X11/Wayland); use the CLIs on headless hosts.
- **Keep `data/` on a local disk** — SQLite WAL + LanceDB dislike network / cloud-synced folders.
- **VLC is optional**, used only for timestamped video playback from the GUI.

## Quick start (Windows or Linux desktop release)

1. Download a desktop release from GitHub Releases:
   - **Windows x64:** use `MultiModalRAG-Windows-Portable.zip` (recommended; extract to a local
     folder such as `C:\RAG`, not OneDrive/network storage, and run `MultiModalRAG.exe` from
     inside `MultiModalRAG-Windows-Portable\`) or the single-file `MultiModalRAG-Windows.exe`.
   - **Linux x64:** use `MultiModalRAG-Linux-Portable.zip` (recommended; extract it, install
     the Qt runtime libraries if needed — see
     [Linux prerequisites](#linux--wsl2-system-prerequisites) — and run
     `./MultiModalRAG-Linux-Portable/MultiModalRAG`) or the single-file `MultiModalRAG-Linux`
     (`chmod +x MultiModalRAG-Linux` then run it).
2. Get a free key from [Google AI Studio](https://aistudio.google.com/app/apikey). The same key
   can be used for the vision and text roles.
3. Open **Settings** and choose the CPU-friendly setup:
   - `EMBEDDING_PROVIDER=LOCAL`, `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`,
     `EMBEDDING_DIMENSION=384`
   - `VLM_PROVIDER=GEMINI`, `VLM_API_KEY=<your key>`
   - `LLM_PROVIDER=GEMINI`, `LLM_API_KEY=<your key>`
   - `SYSTEM_MODE=MULTI_MODAL_RAG`, `ACTIVE_DB_ENGINE=LANCEDB`
4. Click **Add Folder...** or drop files into the inbox, wait for `processed`, then ask a
   question in the chat. If ffmpeg is missing, accept the first-run prompt to download a static
   build next to the executable (on Linux it is marked executable automatically).

Most settings apply live; only storage paths (`DATA_DIR`, `INBOX_DIR`, `LANCEDB_DIR`,
`STATE_DB_PATH`, etc.) need a restart. See [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) for the
full desktop walkthrough, offline/keyword-only setups, GUI details, and troubleshooting.

## Repository layout

```
.
├── pyproject.toml              # deps + optional extras + console scripts
├── requirements.txt            # complete default install (incl. GUI)
├── .env.example                # configuration template
├── Makefile                    # pg-* and app-* helpers
├── src/multimodal_rag/         # the Python package
│   ├── config.py               # pydantic settings + APP_ROOT/MRAG_HOME resolution
│   ├── query.py                # `mrag-query` CLI (retrieval + cited answer)
│   ├── core/                   # VectorRecord, SearchResult, FileSearchGroup
│   ├── search/                 # lexical (BM25), hybrid (RRF), reranker
│   ├── database/               # repository ABC, postgres/lancedb providers, `mrag-db-copy`
│   ├── pipeline/               # parsing, embeddings, media, registry
│   ├── ingestion/              # durable SQLite queue, watcher, worker, `mrag-ingest`
│   ├── gui/                    # PySide6 desktop app (`mrag-gui`)
│   └── utils/                  # api clients, rate limiting, token tracking, embedding budget
├── tests/                      # stdlib unittest suite
├── packaging/pyinstaller/      # PyInstaller spec + build helper (Windows / Linux)
├── docker/multi-modal-rag/     # Dockerfile, compose, init-pgvector.sql
└── docs/                       # design, user guide, refresher
```

## Install

Requirements for Options B–D: **Python >= 3.11** and an API key for whichever cloud providers you choose
(embeddings can run locally instead). Option A (packaged Windows/Linux desktop builds) needs no
Python. See **Requirements & constraints** above.

### Option A — Desktop builds (PyInstaller, Windows x64 / Linux x64)

No Python needed. Every release has a portable folder and a single-file executable for both
platforms. The portable ZIPs contain a self-contained `MultiModalRAG-Windows-Portable/` or
`MultiModalRAG-Linux-Portable/` folder; the single-file builds are one executable and take
longer to start while they extract. The first launch creates `.env` next to the executable
from the bundled template — edit it with your API keys (or use Settings in the GUI, which edits
the same file). Everything (`data/`, `state.db`) lives next to the executable, so the folder
is portable (~1.5 GB extracted).

- **Windows x64:** download `MultiModalRAG-Windows-Portable.zip` (recommended; unzip and run
  `MultiModalRAG.exe` from inside `MultiModalRAG-Windows-Portable\`) or `MultiModalRAG-Windows.exe`
  (single file; run directly). The `.exe` is unsigned, so Windows SmartScreen / antivirus may
  warn on first run.
- **Linux x64:** download `MultiModalRAG-Linux-Portable.zip` (recommended; unzip, install the
  Qt runtime libraries listed in
  [Linux / WSL2 system prerequisites](#linux--wsl2-system-prerequisites) if needed, and run
  `./MultiModalRAG-Linux-Portable/MultiModalRAG`) or `MultiModalRAG-Linux` (single binary;
  `chmod +x MultiModalRAG-Linux`, then run it). The binary is unsigned.
- **ffmpeg:** not bundled. If missing, the GUI offers to download a static build on first
  launch; it is placed next to the executable and marked executable on Linux. You can also
  install `ffmpeg` on `PATH` yourself. Audio-only files and documents work without it.

PyInstaller cannot cross-compile; the release workflow builds both portable and single-file
variants for Windows on `windows-latest` and Linux on `ubuntu-latest` from the same tag.

### Option B — pip (full default)

```bash
# from the repository root
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps   # registers the mrag-* commands (requirements.txt holds only third-party deps)
cp .env.example .env        # then edit .env
mrag-ingest status
```

#### Linux / WSL2 system prerequisites

`requirements.txt` contains the same pip packages on Windows and Linux. On Ubuntu/WSL2,
install the non-pip system libraries separately:

```bash
sudo apt-get update
sudo apt-get install -y python3-venv ffmpeg \
  libgl1 libegl1 libxkbcommon0 libfontconfig1 libdbus-1-3 \
  libxkbcommon-x11-0 libxcb-cursor0 libxcb-xinerama0 \
  libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0
```

- The Qt/xcb libraries are needed by the **PySide6 GUI** (`mrag-gui`) and the packaged Linux
  build; the CLI works without them.
- `ffmpeg` is optional and only needed for video audio extraction.
- `vlc` is optional and only needed for timestamped video playback in the GUI.
- **WSL2 GUI requires WSLg** (Windows 11 / recent WSL2) for an X11/Wayland display; on a
  headless Linux/WSL host use the CLIs instead. Run `mrag-gui` from the Linux venv, not the
  Windows `.venv`.

### Option C — pip extras (fine-grained)

```bash
pip install -e ".[lancedb,parsing,video,audio]"     # multimodal
pip install -e ".[postgres,parsing]"                # doc-only
pip install -e ".[all]"                             # everything incl. Docling/torch
```

A bare `pip install -e .` installs only the pure-Python core (queue + API clients),
so `run`/`worker` will report exactly which backend/extra is missing.

### Option D — Docker (most portable)

```bash
# from the repository root
cp .env.example .env         # compose reads keys from here
# REQUIRED for the bundled Postgres: use the password Postgres should expect
# (or an existing server's password); there is no default.
# POSTGRES_PASSWORD=...   # also set PGADMIN_PASSWORD if you use --profile admin
dc() { docker compose -f docker/multi-modal-rag/docker-compose.yml --env-file .env "$@"; }
MRAG_EXTRAS=parsing dc build app                  # default image (static ffmpeg)
MRAG_EXTRAS=all     dc build app                  # full ML image (large)

# document-only, no ffmpeg, smallest image:
MRAG_TARGET=runtime-slim MRAG_EXTRAS=parsing dc build app

dc run --rm app scan                              # enqueue ./data/inbox
dc up -d app                                      # watch + process
```

Or use the `make app-build` / `make app-up` wrappers, which pass the compose file and
root `.env` automatically.

The default image ships a **static ffmpeg** (single binary) and runs as a non-root user.
Measured sizes: `runtime-slim` **328 MB** → static ffmpeg **525 MB** → apt ffmpeg **955 MB**.
All state lives under the mounted `./data` volume (`state.db`, `inbox/`, `processed/`,
`lancedb_lakehouse/`, ...). The `app` image runs the headless ingestion worker/CLI
(`mrag-ingest run`); it does not expose an HTTP API or the desktop GUI. LanceDB is
the default storage engine inside the container; set `ACTIVE_DB_ENGINE=POSTGRES` in
`.env` and run `make pg-up` (or compose `up -d postgres`) only if you want Postgres.
If you want a small image but occasional video, use `runtime-slim` and bind-mount the host
binary: `-v "$(which ffmpeg):/usr/local/bin/ffmpeg:ro"`.

## Configure

Copy `.env.example` to `.env`, or use **Settings** in the GUI (it edits the same file). Most
settings, including `ACTIVE_DB_ENGINE`, apply live by reloading the backend; storage-path changes
need a restart. For the recommended CPU setup use `EMBEDDING_PROVIDER=LOCAL`,
`EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, `EMBEDDING_DIMENSION=384`, and one Google AI Studio key
in `VLM_API_KEY` + `LLM_API_KEY` for captions and cited answers. Key settings:

| Setting | Purpose |
| --- | --- |
| `SYSTEM_MODE` | `DOC_ONLY_RAG` or `MULTI_MODAL_RAG` (content policy, independent of storage) |
| `ACTIVE_DB_ENGINE` | `LANCEDB` | storage engine; defaults to LanceDB for every mode; set `POSTGRES` to override |
| `EMBEDDING_*` | embeddings purpose: provider, model, `EMBEDDINGS_API_KEY`, dimension |
| `VLM_*` | vision purpose: provider, model, `VLM_API_KEY` |
| `LLM_*` | text purpose: provider, model, `LLM_API_KEY` |
| `SUMMARY_*` | local semantic LexRank (default) or LLM summaries; word/char budgets plus an automatic embedding-token-window clamp |
| `SEARCH_MODE` | `auto` / `chunk` / `summary` / `hybrid` / `keyword` |
| `SEARCH_TOP_K` | retrieved passages before reranking/answer generation |
| `ANSWER_TOP_K` | `3` (default) passages sent to the answer LLM; `0` = all retrieved |
| `ANSWER_MAX_CONTEXT_CHARS` | `24000` (default) hard budget for the fenced answer context |
| `KEYWORD_EXPANSION` | unset → `CORPUS` in keyword-only/no-embedding mode; `OFF` / `CORPUS` / `SYNONYMS` / `CORPUS+SYNONYMS` |
| `TYPO_CORRECTION` | `LOCAL` (default, free SymSpell + unique-prefix completion against indexed words), `LLM` (one text-LLM query rewrite per search), or `OFF` |
| `GUI_THEME` | desktop colors: `Midnight` / `Graphite` / `Ocean` / `Daylight`; applies live |
| `MRAG_HOME` | app root for `.env`, `data/`, `state.db` (default `~/.multimodal_rag`, or cwd when a `.env` is present) |

Providers are configured **by purpose** (embeddings / vlm / llm), each with its own provider, model
and key — the single source of truth. Run `mrag-doctor` to see the resolved configuration.

File-level summaries are local by default (`SUMMARY_PROVIDER=LOCAL`,
`SUMMARY_ALGORITHM=SEMANTIC_LEXRANK`, `SUMMARY_SEMANTIC_UNIT=CHUNK`). This reuses the chunk
vectors already computed during ingestion, so it adds no LLM call and no extra embedding call;
NumPy is used when installed, with a pure-Python frequency fallback. `SUMMARY_TARGET_WORDS` and
`SUMMARY_OUTPUT_MAX_CHARS` are text budgets, independent of `EMBEDDING_DIMENSION`, so they behave
the same with 384-d and 768/1024/1536/3072-d models. They are also bounded by the configured
embedding model's input-token window: summaries that would exceed it are automatically clamped
(and a warning is logged) so the stored text matches the text that was embedded. Chunk source
offsets are used to remove retrieval overlap before sentence selection, so summaries do not
repeat boundary text. Set
`SUMMARY_SEMANTIC_UNIT=SENTENCE` for sentence-level LexRank (one extra embedding pass) or
`SUMMARY_PROVIDER=LLM|AUTO` to use the configured text LLM. All `SUMMARY_*` settings are
available in the GUI Settings screen.

Relative paths resolve against `MRAG_HOME`, not the current working directory.

## Usage

Ingestion:

```bash
mrag-ingest run                 # watch data/inbox/ + process (automatic mode)
mrag-ingest add <file|dir>      # explicit ingest
mrag-ingest scan                # enqueue everything currently in the inbox
mrag-ingest status --failed     # queue stats / failures
mrag-ingest retry all           # requeue failures
mrag-ingest reset-stale         # requeue items stuck in "processing"
mrag-doctor                     # print resolved provider/key/role mapping

# copy the current index to the other DB engine without re-parsing/re-embedding
mrag-db-copy                    # current engine -> the other engine
mrag-db-copy --from LANCEDB --to POSTGRES --replace
```

`mrag-db-copy` preserves stored vectors, chunks, summaries, metadata and timestamps. The target
must use the same embedding dimension (checked before anything is cleared); add `--replace` when
the target already contains records, plus `--yes` to confirm erasing a non-empty target.
It also copies the engine-specific `state.db` queue/status rows when applicable (`--no-state`
skips that). Stop the GUI/ingestion worker before copying, then switch `ACTIVE_DB_ENGINE`.

Switching `ACTIVE_DB_ENGINE` in the GUI/`.env` is handled automatically when `state.db` is shared:
the app reloads the backend and copies only the processed files missing from the current engine
(vectors are reused, no re-parsing/re-embedding). If that sync fails, rows show
`processed (not in index)` and the GUI's **Reindex** button requeues them. `mrag-db-copy`
remains the explicit full-copy tool.

Query (retrieval + optional cited LLM answer):

```bash
mrag-query "the story about a man who owns a mansion"
mrag-query "mansion" --mode summary --answer
mrag-query "invoice 4831" --mode keyword
mrag-query "revenue" --folder /data/processed --json
mrag-query -i                    # interactive REPL
```

### Search modes (`SEARCH_MODE`, GUI dropdown, `mrag-query --mode`)

| Mode | What it searches | Reranked? | When to use |
| --- | --- | --- | --- |
| `auto` (default) | chunk first; falls back to hybrid when retrieval is empty or the LLM answer abstains (keyword when no embedder) | chunk pass: yes; hybrid fallback: yes | cheap fast path with a safety net; chat shows which mode answered |
| `hybrid` | chunk + summary vectors + keyword search, fused with RRF | yes (cross-encoder) | best recall; answers cite the fused top hits |
| `summary` | file-level summary vectors only | no | "which files are about X?" |
| `chunk` | passage-level chunk vectors only (semantic search) | yes (cross-encoder when enabled) | fast literal passage lookup; use `--no-rerank` or `RERANKER_PROVIDER=NONE` for pure vector speed |
| `keyword` | full-text/BM25 over chunks only; no query embedding | no | exact terms, names, codes; optional corpus/synonym expansion |

When `KEYWORD_EXPANSION` is unset, keyword-only and no-embedding searches default to `CORPUS`.
`OFF` keeps the query literal and is best for exact names and codes. `CORPUS` uses
pseudo-relevance feedback from the top lexical hits (for example furniture terms around
“chair”), filtering terms that are too common across the result pool. `SYNONYMS` adds a few
generic synonyms from the bundled compact map, and
`CORPUS+SYNONYMS` combines both. All expansion is local: no model or data download. Lexical
search also matches source paths/filenames, and local typo correction completes unambiguous
prefixes such as `authentica` → `authentication`. Numeric grouping is normalized, so `6000`
matches `6,000`. The keyword path never embeds the query and never runs the cross-encoder.

### Keyword-only mode (no embeddings)

Set `EMBEDDING_PROVIDER=NONE` (and optionally `SEARCH_MODE=keyword`) to run without downloads or
an embedding API key. Ingestion still stores chunks and summaries so keyword search has precise
passages and citations. Later, configure an embedding model again and backfill only the missing
vectors without re-parsing files:

```bash
mrag-ingest backfill-embeddings          # GUI: File > Backfill embeddings
```

`auto` search falls back to keyword when no embedder is available; explicit vector modes
(`chunk`, `summary`, `hybrid`) require embeddings.

`TYPO_CORRECTION=LOCAL` (default) compares unknown query words against the indexed vocabulary
using SymSpell, then completes an unambiguous prefix when no close spelling match exists. It
only changes unknown words, with no API call. `TYPO_CORRECTION=LLM` asks the
configured text LLM to rewrite the query once per search, falling back to local correction if no
LLM is available. Both options are exposed in the GUI Settings screen; `OFF` disables correction.

Desktop GUI (native, Windows/Linux/macOS; not in Docker). Qt Essentials is already included
in `requirements.txt`, so after Option B you can just run it:

```bash
mrag-gui                         # 3-pane window: ingest | chat | preview (+ cited LLM answer)
python -m multimodal_rag         # same GUI (from src/ or after an editable install)
# if you installed via extras instead: pip install -e ".[gui]"
# optional PyInstaller build (run on the target OS: Windows or Linux, from the repository root):
pip install -e ".[gui,build]" && python packaging/pyinstaller/build_gui.py
python packaging/pyinstaller/build_gui.py --onefile   # single-file variant
# GPU build (CUDA-enabled torch/torchvision; see requirements-gpu.txt):
#   pip install -r requirements-gpu.txt
#   pip install -r requirements.txt
#   pip install -e ".[gui,build]"
#   python packaging/pyinstaller/build_gui_gpu.py     # -> dist-gpu/
```

Official release builds use CPU-only PyTorch. To build a CUDA-enabled desktop executable from
source, see [Build a GPU-enabled desktop executable](docs/USER_GUIDE.md#build-a-gpu-enabled-desktop-executable).

> Automatic ingestion requires `mrag-ingest run` (or the Docker `app` service) to be running.
> Files must be dropped in `data/inbox/`; with no loop active, use `scan`/`add`.
>
> The chat input stays disabled until the embedding model and configured reranker have loaded
> and warmed up, and while a search is running, so overlapping queries cannot start.
>
> If `.env` fails validation at startup (for example `ACTIVE_DB_ENGINE=POSTGRES` without a
> valid `POSTGRES_PASSWORD`), the GUI still opens and shows the error in chat. Fix it in
> **Settings** or `.env`; the backend starts automatically once the settings are valid.
> CLI commands still reject invalid settings immediately.

Pipeline handlers are wired in `multimodal_rag/pipeline/registry.py`
(`document`, `audio`, `video`).

### Document parsing (incl. tables)

Documents parse **Docling-first** when it is installed and `DOC_USE_OCR=true`
(GUI: Settings → Document Parsing): layout-aware extraction with tables kept
as Markdown pipe-tables, which chunk cleanly and which answer models read
natively. Otherwise (or for formats Docling doesn't read) lightweight
fallbacks apply (`pypdf` / `python-docx` / `openpyxl`, plain text preserved
without table structure).

Practical notes:

- Use **`.xlsx`, not legacy `.xls`** — Docling reads the former; the latter
  always takes the flat-text fallback.
- Tables survive as *structure*, not computation: lookup questions
  ("who scored highest in physics?") work once indexed, but aggregation
  ("average per subject") stays fragile — RAG retrieves, it doesn't compute.
- Scanned/image-only PDFs need Docling + OCR models (first run downloads a
  few hundred MB); without them such PDFs extract no text.
- `DOC_CHUNK_SIZE` / `DOC_CHUNK_OVERLAP` (words) are upper bounds; chunks are
  sentence-aware, target ~450 tokens, and are always capped at 90% of the
  embedding model's input window so small models (MiniLM/bge-small) never
  silently truncate a passage. With `EMBEDDING_PROVIDER=NONE` (keyword-only
  search) the 450-token target applies without a model-window cap.
  `DOC_CHUNK_TOKENS` / `DOC_CHUNK_OVERLAP_TOKENS` override the target (0 = auto);
  `mrag-doctor` prints the effective chunk budget. Chunks store source offsets, so local summaries remove overlap before
  selecting sentences instead of repeating boundary text. Changing chunk settings
  (or upgrading from an older chunker) requires re-indexing. Very large tables
  still split across chunks.

## Tests

The core suite uses stdlib `unittest` and needs no database, model or GUI
runtime. From the repository root (after an editable install, or with `PYTHONPATH=src`):

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
uvx ruff check tests
```

It covers RRF/context/chunking helpers, storage predicates, queue contention,
worker file moves and path-rewrite failures, db-copy safety checks, and startup
directory handling. A keyword-only LanceDB ingestion smoke test runs when
`lancedb`/`pyarrow` are installed and is skipped otherwise; real Postgres,
model and GUI integration tests are still not part of the default suite.

## Platform support

> **Windows x64 is still the only platform manually verified end-to-end.** The code is written
> to be cross-platform (no OS branching in the core; platform-specific bits are isolated), and
> the release workflow now builds a Linux x64 PyInstaller artifact on Ubuntu in addition to the
> Windows `.exe`. Linux runtime behavior is expected to match Windows, but full manual Linux GUI
> verification is still pending.

| | Linux x64 | macOS | Windows x64 | WSL2 |
| --- | --- | --- | --- | --- |
| **End-to-end manually tested** | no | no | **yes** | no |
| **Packaged desktop build** | CI (Ubuntu) | no | **yes** | no |
| Core + APIs + Postgres backend | expected | expected | yes | expected |
| Audio/video (ffmpeg) | expected | expected | yes | expected |
| LanceDB (multimodal) | AVX2 required | AVX2 required | yes (AVX2) | AVX2 required |
| Desktop GUI (`PySide6-Essentials`) | expected | expected | yes | expected (needs WSLg) |

Notes and caveats:

- **Testing status**: Windows x64 is the only platform exercised manually end-to-end (CLIs, GUI,
  ingestion, LanceDB, and the packaged `.exe`). Linux x64 packaged builds are produced by CI but
  still need manual GUI/runtime verification; macOS/WSL2 source runs are best-effort.
- **AVX2** (runtime limitation, not a design input): `lancedb`/`pylance` crashes with
  `Illegal instruction` on CPUs/VMs without AVX2. Because the engine is decoupled from the
  mode, keep your multimodal content and just set `ACTIVE_DB_ENGINE=POSTGRES` on such hosts.
- **ffmpeg** and **Docker** are system dependencies, not pip-installable.
- **Optional features**: PDF/DOCX/XLSX need `pypdf`/`python-docx`/`openpyxl` (in
  `requirements.txt`); Docling (layout-aware + OCR) and local embeddings/reranker
  (`sentence-transformers`) are optional extras.
- **Storage**: keep `data/` on a local disk; SQLite WAL + LanceDB do not like network
  or cloud-synced filesystems.

## License

MIT
