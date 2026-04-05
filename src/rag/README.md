# RAG Module - Project Documentation Search

One-command documentation indexing for any crypto project.

## Quick Start

```python
from src.rag import AutoRAG

rag = AutoRAG()

# Just give a project name - everything else is automatic
result = await rag.setup_project("EigenLayer")
# 1. Brave API finds docs.eigenlayer.xyz
# 2. Scrapes all pages (handles Cloudflare, GitBook, Docusaurus, etc.)
# 3. Chunks and indexes to Qdrant
# 4. Ready for search!

# Search
results = rag.search("restaking rewards", project="eigenlayer", limit=5)

# Enhanced search (hybrid BM25+dense + reranking)
results = rag.search_enhanced("AVS operator", project="eigenlayer", limit=5)
```

## Pipeline Flow

```
User: "EigenLayer"
    │
    ▼
┌─────────────────────────────────────┐
│  1. BRAVE API DISCOVERY             │
│  - Searches "EigenLayer docs"       │
│  - Filters CDN/asset URLs           │
│  - Scores by relevance              │
│  → Returns: docs.eigenlayer.xyz     │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  2. ROBUST SCRAPER                  │
│  - Platform detection (GitBook,     │
│    Docusaurus, ReadTheDocs, etc.)   │
│  - Cloudflare bypass (TLS spoof)    │
│  - Sitemap-first strategy           │
│  - Fallback to Playwright           │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  3. SMART CHUNKING                  │
│  - ~2048 char chunks                │
│  - 256 char overlap                 │
│  - Preserves structure              │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  4. EMBEDDING & INDEXING            │
│  - BGE-large-en-v1.5 (1024 dims)    │
│  - Qdrant vector store              │
│  - Project-filtered collections     │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  5. SEARCH (v2.0)                   │
│  - Hybrid: BM25 + Dense + RRF       │
│  - Reranking: BGE-reranker-v2-m3    │
│  - Score threshold & dedup          │
└─────────────────────────────────────┘
```

## API Reference

### AutoRAG

```python
from src.rag import AutoRAG

rag = AutoRAG(
    qdrant_url="http://localhost:6333",
    collection_name="smm_project_docs"
)

# Setup a project (auto-discovers docs URL)
result = await rag.setup_project(
    project_name="Zama",           # Required
    docs_url=None,                  # Optional - auto-discovers if not provided
    max_pages=0,                    # 0 = unlimited (full coverage), or set a limit
    force_refresh=False             # Delete existing and re-scrape
)

# Returns SetupResult:
# - success: bool
# - project: str (normalized key)
# - docs_url: str
# - pages_scraped: int
# - chunks_indexed: int
# - duration_seconds: float
# - error: str | None

# Basic search
results = rag.search(query, project=None, limit=5)

# Enhanced search (hybrid + rerank)
results = rag.search_enhanced(query, project=None, limit=5)

# Get LLM context
context = rag.get_context(query, project=None, max_tokens=2000)

# List indexed projects
projects = rag.list_projects()
```

### ProjectDocs (Lower-level API)

```python
from src.rag import ProjectDocs

docs = ProjectDocs()

# Add with explicit URL
result = await docs.add_project(
    url="https://docs.aave.com",
    project="aave",
    max_pages=0  # 0 = unlimited (full coverage)
)

# Search with filters
results = docs.search(
    query="flash loans",
    project="aave",
    limit=5,
    min_score=0.5,        # Score threshold
    dedupe_by_url=True    # One result per page
)

# Delete a project
docs.delete_project("aave")
```

## Supported Platforms

| Platform | Detection | Notes |
|----------|-----------|-------|
| Docusaurus | HTML markers | Client-side hydration handled |
| GitBook | URL/HTML | Multi-space support (e.g., Zama) |
| ReadTheDocs | URL/HTML | Sphinx-based |
| Mintlify | HTML markers | |
| Nextra | HTML markers | Next.js based |
| VitePress | HTML markers | Vue-based |
| Generic | Fallback | Works with most sites |

## Cloudflare Bypass

Uses `curl_cffi` for TLS fingerprint impersonation:
- Spoofs Chrome 120 TLS signature
- Bypasses most bot detection
- Falls back to Playwright if needed

## Search Quality (v2.0)

1. **Hybrid Search**: BM25 (exact keywords) + Dense (semantic) with RRF fusion
2. **Reranking**: Cross-encoder (BGE-reranker-v2-m3) for final ranking
3. **Score Threshold**: Filters low-relevance results (default 0.5)
4. **URL Deduplication**: One result per source page

## Environment Variables

```bash
# Required
BRAVE_API_KEY=...        # For auto-discovery
QDRANT_URL=http://localhost:6333

# Optional
QDRANT_API_KEY=...       # If using Qdrant Cloud
```

## Changelog

### v2.2 (2026-01-09)
- **BREAKING**: Default max_pages changed from 200 to 0 (unlimited) for full coverage
- Added parallel scraping (15 concurrent requests) for 10x faster indexing
- Fixed max_pages=0 handling in Playwright crawler (was breaking unlimited mode)
- Improved code block preservation in markdown output

### v2.1 (2026-01-09)
- Added AutoRAG for one-command project setup
- Fixed GitBook scraping (noise removal bug)
- Fixed sitemap discovery for subpath URLs
- Improved Brave API URL filtering (excludes CDN URLs)

### v2.0
- Added hybrid search (BM25 + dense)
- Added cross-encoder reranking
- Added score threshold and URL deduplication
- BGE query prefix for better retrieval

### v1.0
- Initial release
- Pure dense search
- Basic chunking
