"""
Auto-RAG Pipeline: One-command documentation indexing

Just give a project name, get a fully indexed RAG system.

Usage:
    from src.rag.auto_rag import AutoRAG

    rag = AutoRAG()

    # One command - discovers, scrapes, indexes
    result = await rag.setup_project("Zama")

    # Ready to search
    results = rag.search("What is FHE?", project="zama")
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class SetupResult:
    """Result of auto-setup pipeline."""
    success: bool
    project: str
    docs_url: str
    pages_scraped: int
    chunks_indexed: int
    duration_seconds: float
    error: Optional[str] = None


class AutoRAG:
    """
    Automatic RAG pipeline - from project name to searchable index.

    Flow:
    1. Brave Search API finds documentation URL
    2. RobustDocScraper handles scraping (with Cloudflare bypass)
    3. Content is chunked and indexed in Qdrant
    4. Ready for search queries

    Usage:
        rag = AutoRAG()

        # Setup a new project (auto-discovers docs)
        result = await rag.setup_project("Zama")
        print(f"Indexed {result.chunks_indexed} chunks from {result.docs_url}")

        # Or setup with known URL
        result = await rag.setup_project("Zama", docs_url="https://docs.zama.ai")

        # Search
        results = rag.search("homomorphic encryption", project="zama")

        # Enhanced search (with reranking)
        results = rag.search_enhanced("FHE operations", project="zama")
    """

    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "smm_project_docs",
    ):
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self._docs = None  # Lazy-loaded ProjectDocs

    @property
    def docs(self):
        """Lazy-load ProjectDocs."""
        if self._docs is None:
            from src.rag import ProjectDocs
            self._docs = ProjectDocs(
                qdrant_url=self.qdrant_url,
                collection_name=self.collection_name,
            )
        return self._docs

    async def discover_docs_url(self, project_name: str) -> Optional[str]:
        """
        Use Brave Search API to find documentation URL.

        Args:
            project_name: Name of the project (e.g., "Zama", "EigenLayer")

        Returns:
            Best documentation URL found, or None
        """
        try:
            from src.data.brave_search import BraveSearchClient

            async with BraveSearchClient() as brave:
                # Find docs sites
                docs_sites = await brave.find_docs_sites(project_name)

                if docs_sites:
                    # Return the first (best) match
                    logger.info(f"Found {len(docs_sites)} docs sites for {project_name}")
                    logger.info(f"  Best match: {docs_sites[0]}")
                    return docs_sites[0]

                # Fallback: try common patterns
                logger.info(f"No docs sites found via search, trying common patterns...")

                # Search for official site
                results = await brave.search(f"{project_name} official site")
                for r in results:
                    if r.is_docs:
                        return r.url
                    # Check for docs subdomain
                    if f"docs.{project_name.lower()}" in r.url.lower():
                        return r.url
                    if f"{project_name.lower()}.io/docs" in r.url.lower():
                        return r.url

        except ValueError as e:
            logger.warning(f"Brave API not configured: {e}")
        except Exception as e:
            logger.warning(f"Brave search failed: {e}")

        return None

    async def setup_project(
        self,
        project_name: str,
        docs_url: Optional[str] = None,
        max_pages: int = 0,  # 0 = unlimited, full coverage
        force_refresh: bool = False,
    ) -> SetupResult:
        """
        Complete pipeline: discover docs, scrape, and index.

        Args:
            project_name: Name of the project
            docs_url: Optional explicit docs URL (skips discovery)
            max_pages: Maximum pages to scrape
            force_refresh: Delete existing index and re-scrape

        Returns:
            SetupResult with stats and status
        """
        import time
        start_time = time.time()

        project_key = project_name.lower().replace(" ", "_")

        logger.info(f"Setting up RAG for project: {project_name}")

        # Step 1: Discover docs URL if not provided
        if not docs_url:
            logger.info("Step 1: Discovering documentation URL...")
            docs_url = await self.discover_docs_url(project_name)

            if not docs_url:
                # Last resort: try common patterns directly
                common_patterns = [
                    f"https://docs.{project_key}.ai",
                    f"https://docs.{project_key}.io",
                    f"https://docs.{project_key}.xyz",
                    f"https://docs.{project_key}.org",
                    f"https://{project_key}.gitbook.io",
                ]

                # Try each pattern
                import httpx
                async with httpx.AsyncClient(follow_redirects=True, timeout=10) as client:
                    for pattern in common_patterns:
                        try:
                            resp = await client.head(pattern)
                            if resp.status_code == 200:
                                docs_url = pattern
                                logger.info(f"Found docs at: {docs_url}")
                                break
                        except:
                            continue

                if not docs_url:
                    return SetupResult(
                        success=False,
                        project=project_key,
                        docs_url="",
                        pages_scraped=0,
                        chunks_indexed=0,
                        duration_seconds=time.time() - start_time,
                        error=f"Could not find documentation URL for {project_name}",
                    )

        logger.info(f"Step 1: Using docs URL: {docs_url}")

        # Step 2: Scrape and index
        logger.info("Step 2: Scraping and indexing documentation...")

        try:
            result = await self.docs.add_project(
                url=docs_url,
                project=project_key,
                max_pages=max_pages,
                delete_existing=force_refresh,
            )

            duration = time.time() - start_time

            if result.get("success"):
                logger.info(f"Setup complete for {project_name}!")
                logger.info(f"  Pages: {result.get('pages_scraped', 0)}")
                logger.info(f"  Chunks: {result.get('chunks_indexed', 0)}")
                logger.info(f"  Duration: {duration:.1f}s")

                return SetupResult(
                    success=True,
                    project=project_key,
                    docs_url=docs_url,
                    pages_scraped=result.get("pages_scraped", 0),
                    chunks_indexed=result.get("chunks_indexed", 0),
                    duration_seconds=duration,
                )
            else:
                return SetupResult(
                    success=False,
                    project=project_key,
                    docs_url=docs_url,
                    pages_scraped=0,
                    chunks_indexed=0,
                    duration_seconds=duration,
                    error=result.get("error", "Unknown error during scraping"),
                )

        except Exception as e:
            logger.error(f"Setup failed: {e}")
            return SetupResult(
                success=False,
                project=project_key,
                docs_url=docs_url,
                pages_scraped=0,
                chunks_indexed=0,
                duration_seconds=time.time() - start_time,
                error=str(e),
            )

    def search(
        self,
        query: str,
        project: Optional[str] = None,
        limit: int = 5,
    ) -> list[dict]:
        """
        Search indexed documentation.

        Args:
            query: Search query
            project: Filter by project name
            limit: Max results

        Returns:
            List of relevant chunks
        """
        project_key = project.lower().replace(" ", "_") if project else None
        return self.docs.search(query, project=project_key, limit=limit)

    def search_enhanced(
        self,
        query: str,
        project: Optional[str] = None,
        limit: int = 5,
    ) -> list[dict]:
        """
        Enhanced search with hybrid retrieval and reranking.

        Args:
            query: Search query
            project: Filter by project name
            limit: Max results

        Returns:
            List of relevant chunks (best quality ranking)
        """
        project_key = project.lower().replace(" ", "_") if project else None
        return self.docs.search_enhanced(query, project=project_key, limit=limit)

    def get_context(
        self,
        query: str,
        project: Optional[str] = None,
        max_tokens: int = 2000,
    ) -> str:
        """
        Get formatted context for LLM prompts.

        Args:
            query: Search query
            project: Filter by project
            max_tokens: Token limit

        Returns:
            Formatted context string
        """
        project_key = project.lower().replace(" ", "_") if project else None
        return self.docs.get_context(query, project=project_key, max_tokens=max_tokens)

    def list_projects(self) -> list[str]:
        """List all indexed projects."""
        return self.docs.list_projects()


# =============================================================================
# Convenience Functions
# =============================================================================

async def setup_project(
    project_name: str,
    docs_url: Optional[str] = None,
    max_pages: int = 0,  # 0 = unlimited, full coverage
) -> SetupResult:
    """
    One-liner to setup a project for RAG.

    Usage:
        result = await setup_project("Zama")
        if result.success:
            print(f"Ready! Indexed {result.chunks_indexed} chunks")
    """
    rag = AutoRAG()
    return await rag.setup_project(project_name, docs_url, max_pages)


def setup_project_sync(
    project_name: str,
    docs_url: Optional[str] = None,
    max_pages: int = 0,  # 0 = unlimited, full coverage
) -> SetupResult:
    """Synchronous wrapper for setup_project."""
    return asyncio.run(setup_project(project_name, docs_url, max_pages))


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import sys

    async def main():
        if len(sys.argv) < 2:
            print("Usage: python -m src.rag.auto_rag <project_name> [docs_url]")
            print("Examples:")
            print("  python -m src.rag.auto_rag Zama")
            print("  python -m src.rag.auto_rag EigenLayer https://docs.eigenlayer.xyz")
            sys.exit(1)

        project_name = sys.argv[1]
        docs_url = sys.argv[2] if len(sys.argv) > 2 else None

        print(f"\n{'='*60}")
        print(f"AutoRAG Setup: {project_name}")
        print(f"{'='*60}\n")

        rag = AutoRAG()
        result = await rag.setup_project(project_name, docs_url)

        if result.success:
            print(f"\n{'='*60}")
            print(f"SUCCESS!")
            print(f"{'='*60}")
            print(f"  Project: {result.project}")
            print(f"  Docs URL: {result.docs_url}")
            print(f"  Pages: {result.pages_scraped}")
            print(f"  Chunks: {result.chunks_indexed}")
            print(f"  Duration: {result.duration_seconds:.1f}s")
            print(f"\nReady for search!")
            print(f"  rag.search('your query', project='{result.project}')")
        else:
            print(f"\nFAILED: {result.error}")
            sys.exit(1)

    asyncio.run(main())
