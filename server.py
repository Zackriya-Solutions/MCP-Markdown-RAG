import asyncio
import logging
import os
import json
import fcntl
import threading
import time
from pathlib import Path
from contextlib import contextmanager

logger = logging.getLogger(__name__)

from fastmcp import FastMCP
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.text_splitter import TokenTextSplitter
from pydantic import Field
from pymilvus import MilvusClient, model

from utils import (
    COLLECTION_NAME,
    Entity,
    INDEX_DATA_PATH,
    SearchResult,
    ensure_collection,
    get_changed_files,
    list_md_files,
    update_tracking_file,
)

# Optional BM25 dependencies
try:
    import bm25s
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False

mcp = FastMCP(
    "mcp-markdown-rag",
    instructions="""This MCP server provides semantic search capabilities over markdown files using
    vector embeddings and Milvus database. It combines BM25 keyword search with vector semantic search
    using Reciprocal Rank Fusion (RRF) for optimal results.""",
)

# Vector search setup
if not os.path.exists(INDEX_DATA_PATH):
    os.makedirs(INDEX_DATA_PATH)
milvus_client = MilvusClient(os.path.join(INDEX_DATA_PATH, "milvus_markdown.db"))
embedding_fn = model.dense.SentenceTransformerEmbeddingFunction(
    model_name='sentence-transformers/paraphrase-albert-small-v2',
    device='cpu'
)

# ============================================
# LanceDB setup — singleton connection (memory leak mitigation)
# ============================================
_lancedb_db = None
_lancedb_tables = {}  # project_slug -> table
LANCEDB_ENABLED = os.getenv("LANCEDB_ENABLED", "true").lower() == "true"
LANCEDB_FALLBACK_THRESHOLD = int(os.getenv("LANCEDB_FALLBACK_THRESHOLD", "3"))

def _lancedb_project_slug(project_root: str) -> str:
    """Convert project root path to table name suffix.
    Must match LanceDBBackend._project_slug in incremental_indexer.py."""
    last_component = Path(project_root).name
    return last_component.replace('-', '_').replace(' ', '_')

def _init_lancedb():
    """Initialize module-level LanceDB singleton."""
    global _lancedb_db
    if not LANCEDB_ENABLED:
        return False
    try:
        import lancedb as _lance
        # AVX2 check
        try:
            import cpuinfo
            info = cpuinfo.get_cpu_info()
            if 'avx2' not in info.get('flags', []):
                logger.warning("LanceDB disabled: AVX2 not available")
                return False
        except ImportError:
            logger.warning("py-cpuinfo not installed, skipping AVX2 check")

        # Use a central LanceDB directory
        # Check registry for known project LanceDB dirs, or use a default
        lancedb_dir = os.getenv("LANCEDB_DIR", "")
        if not lancedb_dir:
            # Try to find from registry — registry not loaded yet, read directly
            registry_path = os.environ.get(
                "RAG_REGISTRY_PATH",
                os.path.expanduser("~/.claude/rag-projects.json"),
            )
            if os.path.exists(registry_path):
                try:
                    with open(registry_path) as f:
                        reg_data = json.load(f)
                    for proj_data in reg_data.get("projects", {}).values():
                        proj_root = proj_data.get("root", "")
                        if proj_root:
                            candidate = Path(proj_root) / ".lancedb"
                            if candidate.exists():
                                lancedb_dir = str(candidate)
                                break
                except (json.JSONDecodeError, OSError):
                    pass
        if not lancedb_dir:
            logger.info("No LanceDB directory found, LanceDB disabled")
            return False

        _lancedb_db = _lance.connect(lancedb_dir)
        logger.info(f"LanceDB connected: {lancedb_dir}")

        # Load existing tables
        for tbl_name in _lancedb_db.list_tables():
            if tbl_name.startswith("chunks_"):
                _lancedb_tables[tbl_name] = _lancedb_db.open_table(tbl_name)
                logger.info(f"  LanceDB table: {tbl_name}")

        return True
    except ImportError:
        logger.info("lancedb not installed, LanceDB disabled")
        return False
    except Exception as e:
        logger.warning(f"LanceDB init failed: {e}")
        return False

_lancedb_available = _init_lancedb()

# BM25 hybrid search configuration (config.json > env var > default)
def _cfg(key, default=""):
    cfg = os.path.join(os.path.dirname(__file__), "config.json")
    if os.path.exists(cfg):
        with open(cfg) as f:
            val = json.load(f).get(key)
            if val:
                return val
    val = os.getenv(key)
    if val:
        return val
    return default

BM25_INDEX_DIR = _cfg("BM25_INDEX_DIR", "")
RRF_K = int(_cfg("RRF_K", "60"))

# Registry path for per-project RAG isolation
RAG_REGISTRY_PATH = os.environ.get(
    "RAG_REGISTRY_PATH",
    os.path.expanduser("~/.claude/rag-projects.json"),
)


_registry_mtime = 0.0
_registry_cache: dict = {}


def load_registry() -> dict:
    """Load the project registry with mtime caching. Returns empty dict if not found."""
    global _registry_cache, _registry_mtime
    if not os.path.exists(RAG_REGISTRY_PATH):
        return {}
    try:
        current_mtime = os.path.getmtime(RAG_REGISTRY_PATH)
        if current_mtime == _registry_mtime:
            return _registry_cache
        with open(RAG_REGISTRY_PATH) as f:
            data = json.load(f)
        _registry_cache = data.get("projects", {})
        _registry_mtime = current_mtime
        return _registry_cache
    except (json.JSONDecodeError, OSError):
        return _registry_cache  # Return last good cache on error


# BM25 state — multi-project: keyed by project name
_bm25_indexes: dict = {}       # {project_name: bm25s.BM25}
_bm25_chunks_map: dict = {}    # {project_name: list[dict]}
_bm25_mtimes: dict = {}        # {project_name: float}

# Per-project load locks (thread-safe BM25 loading)
_bm25_load_locks: dict = {}  # {project_name: threading.Lock()}
_bm25_load_locks_lock = threading.Lock()  # protects the dict itself


def _get_project_load_lock(project_name: str) -> threading.Lock:
    with _bm25_load_locks_lock:
        if project_name not in _bm25_load_locks:
            _bm25_load_locks[project_name] = threading.Lock()
        return _bm25_load_locks[project_name]

# Legacy single-project state (backward compat when registry is absent)
_bm25_index = None
_bm25_chunks = []
_bm25_loaded = False
_bm25_mtime = 0  # tracks index directory mtime for auto-reload


# === BM25 File Locking ===

@contextmanager
def bm25_file_lock():
    """Acquire file lock on BM25 index to prevent concurrent writes."""
    if not BM25_INDEX_DIR:
        yield
        return
    lock_path = os.path.join(BM25_INDEX_DIR, ".index.lock")
    os.makedirs(BM25_INDEX_DIR, exist_ok=True)
    with open(lock_path, 'w') as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


# === BM25 Loading ===

def load_bm25():
    """Load BM25 index from disk (bm25s format with mtime auto-reload)."""
    global _bm25_index, _bm25_chunks, _bm25_loaded, _bm25_mtime
    from pathlib import Path

    if not BM25_INDEX_DIR or not os.path.exists(BM25_INDEX_DIR):
        _bm25_loaded = True
        return False

    index_dir = Path(BM25_INDEX_DIR)

    # Check for bm25s index
    params_file = index_dir / "params.index.json"
    if not params_file.exists():
        _bm25_loaded = True
        return False

    # Check mtime for auto-reload (skip reload if unchanged)
    try:
        current_mtime = max(
            os.path.getmtime(str(f))
            for f in index_dir.iterdir()
            if f.is_file()
        )
    except ValueError:
        _bm25_loaded = True
        return False

    if _bm25_loaded and current_mtime == _bm25_mtime:
        return True

    # Load bm25s index
    _bm25_index = bm25s.BM25.load(str(index_dir), mmap=True, load_corpus=False)

    # Load metadata
    meta_json = os.path.join(BM25_INDEX_DIR, "chunk_metadata.json")
    if os.path.exists(meta_json):
        with open(meta_json, 'r') as f:
            _bm25_chunks = json.load(f)
    else:
        _bm25_index = None
        _bm25_loaded = True
        return False

    _bm25_mtime = current_mtime
    _bm25_loaded = True
    return True


def load_bm25_for_project(project_name: str, bm25_dir: str) -> bool:
    """Load or reload BM25 index for a specific project (mtime-based caching)."""
    global _bm25_indexes, _bm25_chunks_map, _bm25_mtimes

    if not bm25_dir or not os.path.exists(bm25_dir):
        return False

    index_path = Path(bm25_dir)
    params_file = index_path / "params.index.json"
    if not params_file.exists():
        return False

    try:
        files = [f for f in index_path.iterdir() if f.is_file()]
        if not files:
            return False
        current_mtime = max(os.path.getmtime(str(f)) for f in files)
    except (ValueError, OSError):
        return False

    lock = _get_project_load_lock(project_name)
    with lock:
        # Skip reload if already current (re-check inside lock)
        if project_name in _bm25_mtimes and current_mtime == _bm25_mtimes[project_name]:
            return True

        # Load bm25s index
        try:
            retriever = bm25s.BM25.load(str(index_path), mmap=True, load_corpus=False)
        except Exception:
            return False

        # Load chunk metadata — defer all dict writes until both are ready
        meta_json = os.path.join(bm25_dir, "chunk_metadata.json")
        if not os.path.exists(meta_json):
            return False

        try:
            with open(meta_json, "r") as f:
                chunks = json.load(f)
        except (json.JSONDecodeError, OSError):
            return False

        # Both loaded successfully — assign atomically
        _bm25_indexes[project_name] = retriever
        _bm25_chunks_map[project_name] = chunks
        _bm25_mtimes[project_name] = current_mtime
        return True


def _search_single_bm25(index, chunks, query: str, k: int, project_name: str = "") -> list[dict]:
    """Run BM25 retrieval against a single index and return result dicts."""
    if index is None or not chunks:
        return []
    query_tokens = bm25s.tokenize([query], stopwords="en")
    results_array, scores_array = index.retrieve(query_tokens, k=min(k, len(chunks)))
    results = []
    for rank, (idx, score) in enumerate(zip(results_array[0], scores_array[0]), 1):
        idx = int(idx)
        if idx < len(chunks) and score > 0:
            chunk = chunks[idx]
            results.append({
                "text": chunk.get("text", ""),
                "filename": chunk.get("filename", ""),
                "path": chunk.get("filepath", chunk.get("path", "")),
                "score": float(score),
                "rank": rank,
                "source": "bm25",
                "project": project_name,
            })
    return results


# === Search Functions ===

async def _search_project_with_timeout(
    project_name: str, bm25_dir: str, query: str, k: int, timeout: float = 5.0
) -> list[dict]:
    """Load and search a single project's BM25 index with a timeout."""
    try:
        loop = asyncio.get_running_loop()

        def _load_and_search():
            t0 = time.perf_counter()
            if not load_bm25_for_project(project_name, bm25_dir):
                return []
            results = _search_single_bm25(
                _bm25_indexes.get(project_name),
                _bm25_chunks_map.get(project_name, []),
                query,
                k,
                project_name=project_name,
            )
            elapsed = time.perf_counter() - t0
            logger.debug(
                f"[BM25] project '{project_name}' search: {elapsed:.3f}s, {len(results)} results"
            )
            return results

        result = await asyncio.wait_for(
            loop.run_in_executor(None, _load_and_search),
            timeout=timeout,
        )
        return result
    except asyncio.TimeoutError:
        logger.warning(f"BM25 search timed out for project {project_name}")
        return []
    except Exception as e:
        logger.warning(f"BM25 search failed for project {project_name}: {e}")
        return []


async def search_bm25(query: str, k: int, project: str = "") -> list[dict]:
    """
    Perform BM25 keyword search.

    Multi-project mode: loads all registered projects from the registry and
    merges results.  Falls back to single-project mode when the registry is
    absent AND BM25_INDEX_DIR is set (backward compatibility).

    project: if non-empty, search only that named project; otherwise all projects.
    Each result dict includes a "project" key indicating its origin.
    Per-project searches are bounded by a 5-second timeout; failed/timed-out
    projects are skipped gracefully.
    """
    registry = load_registry()

    if registry:
        # Determine which projects to search
        if project:
            if project not in registry:
                logger.warning(f"Project '{project}' not found in registry; searching all registered projects")
                projects_to_search = registry
            else:
                projects_to_search = {project: registry[project]}
        else:
            projects_to_search = registry

        # Launch all project searches concurrently with per-project timeout
        tasks = {
            proj_name: _search_project_with_timeout(
                proj_name, proj_info.get("bm25_dir", ""), query, k
            )
            for proj_name, proj_info in projects_to_search.items()
            if proj_info.get("bm25_dir", "")
        }

        task_items = list(tasks.items())
        _t0_gather = time.perf_counter()
        gathered = await asyncio.gather(*[coro for _, coro in task_items], return_exceptions=True)
        _gather_elapsed = time.perf_counter() - _t0_gather

        # Collect successful results
        per_project_results: dict = {}
        projects_searched = []
        for proj_name, result in zip([name for name, _ in task_items], gathered):
            if isinstance(result, Exception):
                logger.warning(f"BM25 search raised for project {proj_name}: {result}")
                continue
            projects_searched.append(proj_name)
            if result:
                per_project_results[proj_name] = [(r, r["score"]) for r in result]

        all_results_count = sum(len(v) for v in per_project_results.values())
        logger.debug(
            f"[BM25] cross-project search: {_gather_elapsed:.3f}s total, "
            f"{all_results_count} results from {len(projects_searched)} projects"
        )

        if not per_project_results:
            return []

        if len(per_project_results) == 1:
            # Single project — return raw scores, no normalization needed
            proj_results = list(per_project_results.values())[0]
            for rank, (result, score) in enumerate(proj_results, 1):
                result['rank'] = rank
            all_results = [r for r, _ in proj_results]
        else:
            # Multi-project — normalize scores per-project before merging so that
            # raw BM25 scores (which are corpus-size-dependent) are comparable.
            all_results = []
            for proj_name, proj_results in per_project_results.items():
                scores = [s for _, s in proj_results]
                min_s, max_s = min(scores), max(scores)
                score_range = max_s - min_s if max_s != min_s else 1.0
                for rank, (result, score) in enumerate(proj_results, 1):
                    normalized = (score - min_s) / score_range
                    result = result.copy()
                    result["score"] = normalized
                    result["rank"] = rank
                    all_results.append(result)

        # Sort by score descending, reassign cross-project ranks
        all_results.sort(key=lambda r: r["score"], reverse=True)
        for i, r in enumerate(all_results[:k], 1):
            r["rank"] = i
        return all_results[:k]

    # Legacy single-project fallback
    global _bm25_index, _bm25_chunks, _bm25_loaded

    if project:
        logger.debug(f"project filter '{project}' ignored in legacy single-project mode (no registry)")

    # Always check for reload (mtime-based)
    load_bm25()

    results = _search_single_bm25(_bm25_index, _bm25_chunks, query, k)
    # Ensure "project" field is present even in legacy mode
    for r in results:
        r.setdefault("project", "")
    return results


def search_vector(query: str, k: int, project: str = "") -> list[dict]:
    """Perform vector semantic search.

    project: if non-empty, restrict results to documents tagged with that project.
    When empty, all documents are searched (backward-compatible with untagged docs).
    """
    query_vectors = embedding_fn.encode_queries([query])
    search_kwargs: dict = {
        "collection_name": COLLECTION_NAME,
        "data": query_vectors,
        "limit": k,
        "output_fields": list(Entity.model_fields.keys()),
    }
    if project:
        # Filter to exact project match; untagged docs (project=="") are excluded.
        search_kwargs["filter"] = f'project == "{project}"'

    res = milvus_client.search(**search_kwargs)

    results = []
    for hits in res:
        for rank, hit in enumerate(hits, 1):
            results.append({
                'text': hit['entity']['text'],
                'filename': hit['entity']['filename'],
                'path': hit['entity']['path'],
                'score': float(hit['distance']),
                'rank': rank,
                'source': 'vector',
                'project': hit['entity'].get('project', ''),
            })

    return results


def reciprocal_rank_fusion(
    bm25_results: list[dict],
    vector_results: list[dict],
    k_rrf: int = 60,
    k_final: int = 10,
) -> list[dict]:
    """
    Merge BM25 and vector rankings using Reciprocal Rank Fusion.
    RRF score = sum(1 / (k + rank)) for each ranking.
    """
    rrf_scores = {}

    def get_key(result: dict) -> str:
        path = result.get('path', result.get('filepath', ''))
        return f"{path}:{result['text'][:100]}"

    # Add BM25 rankings
    for result in bm25_results:
        key = get_key(result)
        if key not in rrf_scores:
            rrf_scores[key] = {
                'result': result,
                'rrf_score': 0.0,
                'bm25_rank': None,
                'vector_rank': None,
            }
        rrf_scores[key]['rrf_score'] += 1.0 / (k_rrf + result['rank'])
        rrf_scores[key]['bm25_rank'] = result['rank']

    # Add vector rankings
    for result in vector_results:
        key = get_key(result)
        if key not in rrf_scores:
            rrf_scores[key] = {
                'result': result,
                'rrf_score': 0.0,
                'bm25_rank': None,
                'vector_rank': None,
            }
        rrf_scores[key]['rrf_score'] += 1.0 / (k_rrf + result['rank'])
        rrf_scores[key]['vector_rank'] = result['rank']

    # Sort by RRF score descending
    sorted_items = sorted(rrf_scores.values(), key=lambda x: x['rrf_score'], reverse=True)

    # Build final results
    fused = []
    for rank, data in enumerate(sorted_items[:k_final], 1):
        result = data['result'].copy()
        result['score'] = data['rrf_score']
        result['rank'] = rank
        result['source'] = 'hybrid'
        result['bm25_rank'] = data['bm25_rank']
        result['vector_rank'] = data['vector_rank']
        fused.append(result)

    return fused


def search_lancedb(query: str, k: int, project: str = "") -> list[dict]:
    """Perform LanceDB hybrid search with per-project table isolation."""
    if not _lancedb_available or not _lancedb_db:
        return []

    try:
        # Determine which tables to search
        if project:
            slug = _lancedb_project_slug(project)
            table_name = f"chunks_{slug}"
            tables_to_search = {table_name: _lancedb_tables.get(table_name)}
            tables_to_search = {tn: v for tn, v in tables_to_search.items() if v is not None}
        else:
            # Search all project tables
            tables_to_search = dict(_lancedb_tables)

        if not tables_to_search:
            return []

        # Generate query vector
        query_vector = embedding_fn.encode_queries([query])[0]

        all_results = []
        for tbl_name, table in tables_to_search.items():
            try:
                results = table.search(query_vector, query_type="hybrid") \
                    .text(query) \
                    .limit(k) \
                    .to_list()
                for i, r in enumerate(results):
                    all_results.append({
                        'text': r.get('text', ''),
                        'filename': r.get('filename', ''),
                        'path': r.get('filepath', ''),
                        'score': float(r.get('_relevance_score', r.get('_distance', 0))),
                        'rank': i + 1,
                        'source': 'lancedb',
                        'project': tbl_name.replace('chunks_', '', 1),
                    })
            except Exception as e:
                logger.warning(f"LanceDB search failed on {tbl_name}: {e}")

        # Sort by score descending and re-rank
        all_results.sort(key=lambda x: x['score'], reverse=True)
        for i, r in enumerate(all_results):
            r['rank'] = i + 1

        return all_results[:k]
    except Exception as e:
        logger.warning(f"LanceDB search failed: {e}")
        return []


# === BM25 Index Building ===

def _resolve_bm25_dir() -> str:
    """Return the BM25 index directory to use.

    Priority:
    1. BM25_INDEX_DIR env/config (legacy single-project mode)
    2. First project in the registry (multi-project mode fallback)
    3. Empty string → BM25 unavailable
    """
    if BM25_INDEX_DIR:
        return BM25_INDEX_DIR
    registry = load_registry()
    if registry:
        first_proj = next(iter(registry.values()))
        return first_proj.get("bm25_dir", "")
    return ""


def update_bm25_index(chunked_nodes, processed_files, force_reindex):
    """Update BM25 index alongside vector index."""
    global _bm25_index, _bm25_chunks, _bm25_loaded, _bm25_mtime

    effective_bm25_dir = _resolve_bm25_dir()
    if not effective_bm25_dir or not HAS_BM25:
        return {"bm25_updated": False, "bm25_reason": "BM25 not configured"}

    # Use resolved dir for locking and saving
    lock_path = os.path.join(effective_bm25_dir, ".index.lock")
    import fcntl as _fcntl

    @contextmanager
    def _resolved_lock():
        os.makedirs(effective_bm25_dir, exist_ok=True)
        with open(lock_path, 'w') as _f:
            try:
                _fcntl.flock(_f.fileno(), _fcntl.LOCK_EX)
                yield
            finally:
                _fcntl.flock(_f.fileno(), _fcntl.LOCK_UN)

    with _resolved_lock():
        if force_reindex:
            # Full rebuild
            new_chunks = []
            for i, node in enumerate(chunked_nodes):
                if node.text.strip():
                    new_chunks.append({
                        'chunk_id': i,
                        'text': node.text,
                        'filename': node.metadata.get('file_name', ''),
                        'filepath': node.metadata.get('file_path', ''),
                        'file_hash': '',
                        'session_id': '',
                    })

            corpus_texts = [c['text'] for c in new_chunks]
            if corpus_texts:
                corpus_tokens = bm25s.tokenize(corpus_texts, stopwords="en")
                _bm25_index = bm25s.BM25()
                _bm25_index.index(corpus_tokens)
            else:
                _bm25_index = None
            _bm25_chunks = new_chunks
        else:
            # Incremental: load existing, update changed files
            if not _bm25_loaded:
                load_bm25()

            if _bm25_index is None:
                _bm25_chunks = []

            # Remove chunks from modified files
            modified_paths = set(processed_files)
            _bm25_chunks = [
                c for c in _bm25_chunks
                if c.get('filepath', c.get('path', '')) not in modified_paths
            ]

            # Add new chunks
            offset = len(_bm25_chunks)
            for i, node in enumerate(chunked_nodes):
                if node.text.strip():
                    _bm25_chunks.append({
                        'chunk_id': offset + i,
                        'text': node.text,
                        'filename': node.metadata.get('file_name', ''),
                        'filepath': node.metadata.get('file_path', ''),
                        'file_hash': '',
                        'session_id': '',
                    })

            # Rebuild BM25 from all chunks
            corpus_texts = [c['text'] for c in _bm25_chunks]
            if corpus_texts:
                corpus_tokens = bm25s.tokenize(corpus_texts, stopwords="en")
                _bm25_index = bm25s.BM25()
                _bm25_index.index(corpus_tokens)
            else:
                _bm25_index = None

            # Renumber chunk IDs
            for i, c in enumerate(_bm25_chunks):
                c['chunk_id'] = i

        # Save to disk
        save_bm25_to_disk(effective_bm25_dir)

        _bm25_loaded = True
        _bm25_mtime = 0  # Reset mtime to force reload on next search
        return {"bm25_updated": True, "bm25_chunks": len(_bm25_chunks)}


def save_bm25_to_disk(target_dir: str = ""):
    """Save BM25 index and metadata to target_dir (defaults to BM25_INDEX_DIR)."""
    save_dir = target_dir or BM25_INDEX_DIR
    if not save_dir or _bm25_index is None:
        return

    os.makedirs(save_dir, exist_ok=True)

    # Save bm25s index (native directory format)
    _bm25_index.save(save_dir, corpus=_bm25_chunks)

    # Save metadata as JSON
    meta_file = os.path.join(save_dir, "chunk_metadata.json")
    with open(meta_file, 'w') as f:
        json.dump(_bm25_chunks, f)


# === MCP Tools ===

@mcp.tool(
    name="index_documents",
    description="Index Markdown files for semantic search using Milvus and BM25.",
    tags={"index", "vectorize", "store"},
)
async def index_documents(
    current_working_directory: str = Field(description="Current working directory"),
    directory: str = Field("", description="Directory to index"),
    recursive: bool = Field(False, description="Recursively index subdirectories"),
    force_reindex: bool = Field(False, description="Force reindex"),
):
    target_path = os.path.join(current_working_directory, directory)

    if not os.path.exists(target_path):
        return {"message": "Directory does not exist!"}

    # Reject /tmp/ paths and paths that are clearly test artifacts.
    # Allow override via ALLOW_TMP_INDEXING=1 for testing.
    if os.getenv("ALLOW_TMP_INDEXING", "").strip() != "1":
        resolved_target = str(Path(target_path).resolve())
        if resolved_target.startswith("/tmp/") or resolved_target == "/tmp":
            logger.warning(f"index_documents: rejecting /tmp/ path: {resolved_target}")
            return {"message": f"Rejected: indexing of /tmp/ paths is not allowed. Path: {resolved_target}"}

    if force_reindex:
        if milvus_client.has_collection(COLLECTION_NAME):
            milvus_client.drop_collection(COLLECTION_NAME)
        ensure_collection(milvus_client)

        all_files = list_md_files(target_path, recursive=recursive)
        documents = SimpleDirectoryReader(
            input_files=all_files, required_exts=[".md"]
        ).load_data()
        processed_files = [doc.metadata["file_path"] for doc in documents]
    else:
        changed_files = get_changed_files(target_path, recursive=recursive)

        if not changed_files:
            return {"message": "Already up to date, Nothing to index!"}
        ensure_collection(milvus_client)
        for file_path in changed_files:
            try:
                milvus_client.delete(
                    collection_name=COLLECTION_NAME, filter=f"path == '{file_path}'"
                )
            except Exception:
                continue

        documents = SimpleDirectoryReader(
            input_files=changed_files, required_exts=[".md"]
        ).load_data()
        processed_files = changed_files

    # Convert to nodes and chunk
    nodes = MarkdownNodeParser().get_nodes_from_documents(documents)
    chunked_nodes = TokenTextSplitter(
        chunk_size=512, chunk_overlap=100
    ).get_nodes_from_documents(nodes)
    chunked_nodes = [node for node in chunked_nodes if node.text.strip()]

    # Resolve project name for tagging: find the registered project whose root
    # is an ancestor of (or equal to) target_path.
    resolved_target = str(Path(target_path).resolve())
    registry = load_registry()
    project_tag = ""
    for proj_key, proj_info in registry.items():
        proj_root = str(Path(proj_info.get("root", proj_key)).resolve())
        if resolved_target == proj_root or resolved_target.startswith(proj_root + os.sep):
            project_tag = proj_key
            break

    # Vector index: embed and insert
    texts = [node.text for node in chunked_nodes]
    vectors = embedding_fn.encode_documents(texts)
    data = [
        {
            "vector": vector,
            "text": node.text,
            "filename": node.metadata["file_name"],
            "path": node.metadata["file_path"],
            "project": project_tag,
        }
        for vector, node in zip(vectors, chunked_nodes)
    ]
    res = milvus_client.insert(collection_name=COLLECTION_NAME, data=data)

    # Update vector tracking file
    update_tracking_file(processed_files)

    # BM25 index update
    bm25_result = {"bm25_updated": False}
    effective_bm25_dir = _resolve_bm25_dir()
    if effective_bm25_dir and HAS_BM25:
        try:
            bm25_result = update_bm25_index(chunked_nodes, processed_files, force_reindex)
        except Exception as e:
            bm25_result = {"bm25_updated": False, "bm25_error": str(e)}

    # LanceDB index update
    resolved_path = Path(target_path)
    lancedb_result = {"lancedb_updated": False}
    if _lancedb_available:
        try:
            import pyarrow as pa
            slug = _lancedb_project_slug(str(resolved_path))
            table_name = f"chunks_{slug}"

            lancedb_data = []
            for i, (vector, node) in enumerate(zip(vectors, chunked_nodes)):
                lancedb_data.append({
                    "chunk_id": i,
                    "text": node.text,
                    "filename": node.metadata.get("file_name", ""),
                    "filepath": node.metadata.get("file_path", str(resolved_path)),
                    "file_hash": "",
                    "session_id": "",
                    "project": str(resolved_path),
                    "version": "final",
                    "indexed_at": "",
                    "is_compacted": False,
                    "source_checkpoint": "",
                    "vector": vector,
                })

            if force_reindex and table_name in _lancedb_tables:
                _lancedb_db.drop_table(table_name)
                del _lancedb_tables[table_name]

            if table_name in _lancedb_tables:
                _lancedb_tables[table_name].add(lancedb_data)
            else:
                table = _lancedb_db.create_table(table_name, lancedb_data)
                _lancedb_tables[table_name] = table

            # Rebuild FTS
            _lancedb_tables[table_name].create_fts_index("text", replace=True)
            lancedb_result = {"lancedb_updated": True, "lancedb_chunks": len(lancedb_data)}
        except Exception as e:
            lancedb_result = {"lancedb_updated": False, "lancedb_error": str(e)}

    return {
        **res,
        **bm25_result,
        **lancedb_result,
        "message": "Full reindex" if force_reindex else "Incremental update",
        "processed_files": len(processed_files),
        "total_chunks": len(chunked_nodes),
        "files": [os.path.basename(f) for f in processed_files],
    }


@mcp.tool(
    name="search_documents",
    description="Search for semantically relevant documents using hybrid BM25+vector search with RRF fusion",
    tags={"search", "query"},
)
async def search_documents(
    query: str = Field(description="Query to search for"),
    k: int = Field(5, description="Number of documents to return"),
    project: str = Field(
        "",
        description=(
            "Optional project name to scope the search. "
            "Empty string searches all registered projects (default). "
            "Non-empty restricts to the named project only."
        ),
    ),
):
    # Retrieve more candidates for fusion
    k_retrieval = max(k * 3, 25)

    # Try LanceDB first (if available)
    lancedb_results = []
    if _lancedb_available:
        lancedb_results = search_lancedb(query, k=k, project=project)

    if len(lancedb_results) >= LANCEDB_FALLBACK_THRESHOLD:
        # LanceDB primary path
        fused = lancedb_results[:k]
        mode_label = f"lancedb-hybrid | Results: {len(fused)}"
    else:
        vector_results = search_vector(query, k=k_retrieval, project=project)

        # BM25 search (if available) — pass project filter
        bm25_results = await search_bm25(query, k=k_retrieval, project=project)

        if bm25_results:
            fused = reciprocal_rank_fusion(bm25_results, vector_results, k_rrf=RRF_K, k_final=k)
            mode_label = "hybrid (BM25+vector)"
        else:
            fused = [
                {
                    'text': r['text'],
                    'filename': r['filename'],
                    'path': r.get('path', ''),
                    'score': r['score'],
                    'source': 'vector',
                    'rank': i + 1,
                    'bm25_rank': None,
                    'vector_rank': i + 1,
                    'project': project,
                }
                for i, r in enumerate(vector_results[:k])
            ]
            mode_label = "vector-only (BM25 not available)"

        if lancedb_results:
            mode_label += " [LanceDB insufficient, fell back]"

    header = f"Search mode: {mode_label} | Results: {len(fused)}"
    if project:
        header += f" | Project: {project}"
    header += "\n\n"

    return header + "\n---\n".join(
        [
            f"File: **{res['filename']}** (rank: {res['rank']}, score: {res['score']:.4f}, source: {res['source']}, BM25: {res.get('bm25_rank', '-')}, Vector: {res.get('vector_rank', '-')}, project: {res.get('project', '')})\n---\nText: {res['text']}\n---\n"
            for res in fused
        ]
    )


@mcp.tool(
    name="clear_index",
    description="Clear the vector database's collection, BM25 index, and reset tracking files",
    tags={"clear", "reset"},
)
async def clear_index():
    global _bm25_index, _bm25_chunks, _bm25_loaded, _bm25_indexes, _bm25_chunks_map, _bm25_mtimes

    ensure_collection(milvus_client)
    res = milvus_client.delete(collection_name=COLLECTION_NAME, filter="id >= 0")
    update_tracking_file([], is_clear=True)

    # Clear multi-project BM25 state
    _bm25_indexes.clear()
    _bm25_chunks_map.clear()
    _bm25_mtimes.clear()

    # Clear per-project on-disk BM25 files
    registry = load_registry()
    for proj_name, proj_info in registry.items():
        bm25_dir = proj_info.get("bm25_dir", "")
        if bm25_dir and os.path.exists(bm25_dir):
            for f in Path(bm25_dir).iterdir():
                if f.is_file() and not f.name.startswith('.'):
                    try:
                        f.unlink()
                    except OSError:
                        pass

    # Clear BM25 state and files
    if BM25_INDEX_DIR and os.path.exists(BM25_INDEX_DIR):
        _bm25_index = None
        _bm25_chunks = []
        _bm25_loaded = False
        _bm25_mtime = 0
        # Remove bm25s index files and metadata
        for fname in os.listdir(BM25_INDEX_DIR):
            if fname.endswith(('.json', '.npy', '.jsonl')) and not fname.startswith('.'):
                fpath = os.path.join(BM25_INDEX_DIR, fname)
                try:
                    os.remove(fpath)
                except OSError:
                    pass

    # Clear LanceDB tables
    if _lancedb_available and _lancedb_db:
        try:
            for tbl_name in list(_lancedb_tables.keys()):
                _lancedb_db.drop_table(tbl_name)
            _lancedb_tables.clear()
            logger.info("LanceDB tables cleared")
        except Exception as e:
            logger.warning(f"LanceDB clear failed: {e}")

    return res


if __name__ == "__main__":
    mcp.run(transport="stdio")
