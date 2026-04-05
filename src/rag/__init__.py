"""
RAG Module - Project Documentation Search
High-level API for customers to add and search project docs.

v2.0: Added hybrid search (BM25 + dense) and cross-encoder reranking
v2.1: Added AutoRAG for one-command project setup
"""

import asyncio
from typing import Optional
from .robust_scraper import (
    RobustDocScraper,
    SmartChunker,
    DocIndexer,
    scrape_and_index,
)
from .reranker import Reranker, CachedReranker
from .hybrid_search import HybridSearcher
from .auto_rag import AutoRAG, setup_project, setup_project_sync, SetupResult


class ProjectDocs:
    """
    High-level API for project documentation RAG.

    Usage:
        docs = ProjectDocs()

        # Add a project's documentation
        result = await docs.add_project(
            url="https://docs.aave.com",
            project="aave",
            max_pages=100
        )

        # Search for relevant content
        results = docs.search("How do flash loans work?", project="aave")

        # Get formatted context for LLM
        context = docs.get_context("flash loans", project="aave", max_tokens=2000)

        # Delete a project
        docs.delete_project("aave")
    """

    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "smm_project_docs",
        embedding_model: str = "BAAI/bge-large-en-v1.5",
        reranker_model: str = "BAAI/bge-reranker-v2-m3",
    ):
        """
        Initialize ProjectDocs.

        Args:
            qdrant_url: Qdrant server URL
            collection_name: Collection to store docs in
            embedding_model: SentenceTransformer model for embeddings
            reranker_model: Cross-encoder model for reranking
        """
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self._indexer: Optional[DocIndexer] = None
        self._reranker: Optional[Reranker] = None
        self._hybrid: Optional[HybridSearcher] = None

    @property
    def indexer(self) -> DocIndexer:
        """Lazy-load indexer (loads embedding model)."""
        if self._indexer is None:
            self._indexer = DocIndexer(
                qdrant_url=self.qdrant_url,
                collection_name=self.collection_name,
                embedding_model=self.embedding_model,
            )
        return self._indexer

    @property
    def reranker(self) -> Reranker:
        """Lazy-load reranker (loads cross-encoder model)."""
        if self._reranker is None:
            self._reranker = Reranker(model_name=self.reranker_model)
        return self._reranker

    @property
    def hybrid(self) -> HybridSearcher:
        """Lazy-load hybrid searcher."""
        if self._hybrid is None:
            self._hybrid = HybridSearcher(self.indexer)
        return self._hybrid

    async def add_project(
        self,
        url: str,
        project: str,
        max_pages: int = 0,  # 0 = unlimited, full coverage
        delete_existing: bool = True,
    ) -> dict:
        """
        Scrape and index a project's documentation.

        Args:
            url: Documentation site URL
            project: Project name (used for filtering)
            max_pages: Maximum pages to scrape
            delete_existing: Delete existing docs for this project first

        Returns:
            dict with scraping stats:
            {
                "success": True/False,
                "project": "aave",
                "platform": "docusaurus",
                "pages_scraped": 50,
                "pages_failed": 2,
                "coverage_percent": 96.2,
                "chunks_indexed": 150,
                "duration_seconds": 45.3,
                "failed_urls": ["..."]
            }
        """
        # Delete existing first
        if delete_existing:
            try:
                self.indexer.delete_project(project)
            except Exception:
                pass  # Collection might not exist yet

        # Scrape
        scraper = RobustDocScraper(max_pages=max_pages)
        result = await scraper.scrape(url, project)

        if not result.pages:
            return {
                "success": False,
                "project": project,
                "error": "No pages scraped - site may be protected",
                "platform": result.platform,
                "failed_urls": result.failed_urls[:10],
            }

        # Chunk
        chunker = SmartChunker()
        chunks = chunker.chunk_pages(result.pages)

        # Index
        self.indexer.index_chunks(chunks)

        return {
            "success": True,
            "project": project,
            "platform": result.platform,
            "pages_scraped": result.total_scraped,
            "pages_failed": result.total_failed,
            "coverage_percent": result.coverage_percent,
            "chunks_indexed": len(chunks),
            "duration_seconds": result.duration_seconds,
            "failed_urls": result.failed_urls[:10],
        }

    def add_project_sync(
        self,
        url: str,
        project: str,
        max_pages: int = 0,  # 0 = unlimited, full coverage
        delete_existing: bool = True,
    ) -> dict:
        """Synchronous wrapper for add_project."""
        return asyncio.run(self.add_project(url, project, max_pages, delete_existing))

    def search(
        self,
        query: str,
        project: Optional[str] = None,
        limit: int = 5,
        min_score: float = 0.5,
        dedupe_by_url: bool = True,
    ) -> list[dict]:
        """
        Search for relevant documentation chunks.

        Args:
            query: Search query
            project: Filter by project (optional)
            limit: Max results to return
            min_score: Minimum relevance score threshold (default 0.5)
            dedupe_by_url: Keep only highest scoring chunk per URL (default True)

        Returns:
            List of results:
            [
                {
                    "text": "Flash loans allow...",
                    "url": "https://docs.aave.com/...",
                    "project": "aave",
                    "title": "Flash Loans",
                    "score": 0.89
                },
                ...
            ]
        """
        # Get more results for filtering
        raw_results = self.indexer.search(query, project=project, limit=limit * 3)

        # Filter by minimum score
        filtered = [r for r in raw_results if r["score"] >= min_score]

        # Deduplicate by URL (keep highest scoring chunk per page)
        if dedupe_by_url and filtered:
            seen_urls: dict[str, dict] = {}
            for r in filtered:
                url = r["url"]
                if url not in seen_urls or r["score"] > seen_urls[url]["score"]:
                    seen_urls[url] = r
            filtered = list(seen_urls.values())
            # Re-sort after dedup
            filtered.sort(key=lambda x: x["score"], reverse=True)

        return filtered[:limit]

    def search_enhanced(
        self,
        query: str,
        project: Optional[str] = None,
        limit: int = 5,
        use_hybrid: bool = True,
        use_rerank: bool = True,
        candidates: int = 20,
    ) -> list[dict]:
        """
        Enhanced search with hybrid retrieval and cross-encoder reranking.

        This is the recommended search method for best quality results.
        It combines:
        1. Hybrid search (BM25 + dense) with RRF fusion
        2. Cross-encoder reranking for final ranking

        Args:
            query: Search query
            project: Filter by project
            limit: Number of final results
            use_hybrid: Use BM25 + dense fusion (default True)
            use_rerank: Use cross-encoder reranking (default True)
            candidates: Number of candidates for reranking

        Returns:
            List of results with highest quality ranking
        """
        # Step 1: Get candidates
        if use_hybrid:
            # Hybrid search with RRF fusion
            results = self.hybrid.search(
                query,
                project=project,
                limit=candidates,
                dense_candidates=candidates,
                bm25_candidates=candidates,
            )
        else:
            # Plain dense search
            results = self.indexer.search(query, project=project, limit=candidates)

        if not results:
            return []

        # Step 2: Deduplicate by URL (keep highest scoring chunk per page)
        seen_urls: dict[str, dict] = {}
        for r in results:
            url = r.get("url", "")
            if url not in seen_urls:
                seen_urls[url] = r
        results = list(seen_urls.values())

        # Step 3: Rerank with cross-encoder
        if use_rerank and len(results) > 1:
            results = self.reranker.rerank(query, results, top_k=limit)
        else:
            results = results[:limit]

        return results

    def get_context(
        self,
        query: str,
        project: Optional[str] = None,
        max_tokens: int = 2000,
        limit: int = 10,
        include_header: bool = True,
        include_scores: bool = False,
    ) -> str:
        """
        Get formatted context for LLM prompts.

        Args:
            query: Search query
            project: Filter by project (optional)
            max_tokens: Approximate max tokens
            limit: Max chunks to consider
            include_header: Add instruction header for LLM
            include_scores: Show relevance scores in output

        Returns:
            Formatted string with relevant documentation context
        """
        results = self.search(query, project=project, limit=limit)

        if not results:
            return ""

        # Token counting (prefer tiktoken, fallback to chars/4)
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            count_tokens = lambda x: len(enc.encode(x))
        except ImportError:
            count_tokens = lambda x: len(x) // 4

        # Build context
        context_parts = []

        # Optional header with instructions
        if include_header:
            header = (
                "## Relevant Documentation\n\n"
                "Use the following documentation excerpts to answer the question. "
                "Cite sources when possible.\n"
            )
            context_parts.append(header)

        total_tokens = count_tokens("\n".join(context_parts)) if context_parts else 0

        for i, r in enumerate(results, 1):
            # Format with optional score
            score_str = f" (relevance: {r['score']:.0%})" if include_scores else ""
            chunk = f"### [{i}] {r['title']}{score_str}\n"
            chunk += f"Source: {r['url']}\n\n"
            chunk += r["text"]
            chunk += "\n"

            chunk_tokens = count_tokens(chunk)

            if total_tokens + chunk_tokens > max_tokens:
                # Truncate if needed
                remaining_tokens = max_tokens - total_tokens - 20
                if remaining_tokens > 50:
                    # Rough truncation (4 chars per token estimate)
                    truncated = chunk[: remaining_tokens * 4] + "..."
                    context_parts.append(truncated)
                break

            context_parts.append(chunk)
            total_tokens += chunk_tokens

        return "\n\n---\n\n".join(context_parts)

    def delete_project(self, project: str) -> None:
        """
        Delete all indexed documentation for a project.

        Args:
            project: Project name to delete
        """
        self.indexer.delete_project(project)

    def list_projects(self) -> list[str]:
        """
        List all indexed projects.

        Returns:
            List of project names
        """
        from qdrant_client.models import ScrollRequest

        # Get unique project values
        projects = set()
        offset = None

        while True:
            results = self.indexer.qdrant.scroll(
                collection_name=self.collection_name,
                limit=100,
                offset=offset,
                with_payload=["project"],
                with_vectors=False,
            )

            points, offset = results

            for point in points:
                if "project" in point.payload:
                    projects.add(point.payload["project"])

            if offset is None:
                break

        return sorted(projects)


# Convenience functions
async def add_docs(url: str, project: str, max_pages: int = 0) -> dict:
    """Quick function to add documentation. max_pages=0 means unlimited."""
    docs = ProjectDocs()
    return await docs.add_project(url, project, max_pages)


def search_docs(query: str, project: Optional[str] = None, limit: int = 5) -> list[dict]:
    """Quick function to search documentation."""
    docs = ProjectDocs()
    return docs.search(query, project, limit)


def get_doc_context(query: str, project: Optional[str] = None, max_tokens: int = 2000) -> str:
    """Quick function to get LLM context."""
    docs = ProjectDocs()
    return docs.get_context(query, project, max_tokens)


# Export main classes
__all__ = [
    # Main API
    "ProjectDocs",
    "add_docs",
    "search_docs",
    "get_doc_context",
    # Auto RAG (v2.1) - one-command setup
    "AutoRAG",
    "setup_project",
    "setup_project_sync",
    "SetupResult",
    # Scraper components
    "scrape_and_index",
    "RobustDocScraper",
    "SmartChunker",
    "DocIndexer",
    # RAG quality improvements (v2.0)
    "Reranker",
    "CachedReranker",
    "HybridSearcher",
]
