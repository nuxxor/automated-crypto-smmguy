"""
Brave Search API Client

Discovers project documentation URLs via Brave Search API.
Used for building project knowledge bases for RAG.

API Docs: https://api.search.brave.com/app/documentation/web-search
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

import httpx

from src.config import get_settings

logger = logging.getLogger(__name__)

BRAVE_API_URL = "https://api.search.brave.com/res/v1/web/search"


@dataclass
class SearchResult:
    """A single search result."""
    title: str
    url: str
    description: str
    age: str | None = None  # e.g., "2 days ago"
    is_docs: bool = False  # True if likely documentation
    extra_snippets: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        return f"SearchResult(title={self.title[:40]}..., url={self.url})"


class BraveSearchClient:
    """
    Brave Search API client for documentation discovery.

    Usage:
        async with BraveSearchClient() as client:
            results = await client.search_docs("eigenlayer")
            for r in results:
                print(r.url)
    """

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 30.0,
    ):
        settings = get_settings()
        self.api_key = api_key or settings.brave_api_key
        if not self.api_key:
            raise ValueError("BRAVE_API_KEY not set in environment")
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "BraveSearchClient":
        self._client = httpx.AsyncClient(
            timeout=self.timeout,
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "X-Subscription-Token": self.api_key,
            },
        )
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client:
            await self._client.aclose()

    async def _rate_limit_wait(self) -> None:
        """Respect Brave API rate limit (1 req/sec on free plan)."""
        import time

        # Acquire lock to serialize requests
        if not hasattr(self, "_rate_lock"):
            self._rate_lock = asyncio.Lock()

        async with self._rate_lock:
            now = time.monotonic()
            if hasattr(self, "_last_request_end"):
                elapsed = now - self._last_request_end
                wait_time = 1.2 - elapsed  # 1.2 sec to be extra safe
                if wait_time > 0:
                    logger.debug(f"Rate limit: waiting {wait_time:.2f}s")
                    await asyncio.sleep(wait_time)

    def _mark_request_complete(self) -> None:
        """Mark request as complete for rate limiting."""
        import time
        self._last_request_end = time.monotonic()

    async def search(
        self,
        query: str,
        count: int = 20,
        country: str = "us",
        freshness: str | None = None,  # pd (24h), pw (week), pm (month), py (year)
    ) -> list[SearchResult]:
        """
        Perform a web search.

        Args:
            query: Search query
            count: Number of results (max 20)
            country: Country code for results
            freshness: Filter by age (pd, pw, pm, py)

        Returns:
            List of SearchResult objects
        """
        if not self._client:
            raise RuntimeError("Client not initialized. Use async with.")

        # Rate limit
        await self._rate_limit_wait()

        params = {
            "q": query,
            "count": min(count, 20),
            "country": country,
            "text_decorations": False,
        }
        if freshness:
            params["freshness"] = freshness

        try:
            response = await self._client.get(BRAVE_API_URL, params=params)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as e:
            logger.error(f"Brave API error: {e.response.status_code} - {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Brave search failed: {e}")
            raise
        finally:
            # Mark request complete for rate limiting (even on error)
            self._mark_request_complete()

        results = []
        web_results = data.get("web", {}).get("results", [])

        for item in web_results:
            url = item.get("url", "")
            result = SearchResult(
                title=item.get("title", ""),
                url=url,
                description=item.get("description", ""),
                age=item.get("age"),
                is_docs=self._is_docs_url(url),
                extra_snippets=item.get("extra_snippets", []),
            )
            results.append(result)

        logger.info(f"Brave search '{query}': {len(results)} results")
        return results

    async def search_news(
        self,
        query: str,
        days: int = 7,
        count: int = 10,
    ) -> list[SearchResult]:
        """
        Search for recent crypto news about a topic.

        Args:
            query: Search query (e.g., project name)
            days: Freshness filter (1=24h, 7=week, 30=month)
            count: Number of results

        Returns:
            List of news articles (crypto-related only)
        """
        # Map days to Brave freshness parameter
        if days <= 1:
            freshness = "pd"  # past day
        elif days <= 7:
            freshness = "pw"  # past week
        elif days <= 30:
            freshness = "pm"  # past month
        else:
            freshness = "py"  # past year

        # Search with crypto-specific query to filter irrelevant results
        news_query = f"{query} crypto OR defi OR blockchain OR token news"
        results = await self.search(news_query, count=count * 2, freshness=freshness)

        # Crypto news sources (whitelist)
        crypto_sources = [
            "decrypt.co", "coindesk.com", "cointelegraph.com", "theblock.co",
            "blockworks.co", "cryptoslate.com", "defiant.io", "bankless.com",
            "dailyhodl.com", "bitcoinmagazine.com", "messari.io", "dune.com",
            "ambcrypto.com", "beincrypto.com", "cryptobriefing.com",
            "medium.com", "mirror.xyz", "twitter.com", "x.com",
        ]

        # Irrelevant sources (blacklist)
        irrelevant_sources = [
            "bbc.com", "bbc.co.uk", "cnn.com", "nytimes.com", "theguardian.com",
            "lancs.live", "ipswich", "met office", "weather",
            "reuters.com/technology",  # Often generic tech news
        ]

        # Filter results
        news_results = []
        for r in results:
            url_lower = r.url.lower()
            title_lower = r.title.lower()
            desc_lower = r.description.lower()

            # Skip documentation and reference pages
            if any(x in url_lower for x in ["docs.", "/docs", "github.com", "gitbook"]):
                continue

            # Skip irrelevant sources
            if any(x in url_lower or x in title_lower for x in irrelevant_sources):
                continue

            # Check if it's crypto-related content
            crypto_keywords = ["crypto", "defi", "blockchain", "token", "tvl", "yield",
                             "staking", "liquidity", "protocol", "eth", "btc",
                             "airdrop", "dao", "nft", "web3", query.lower()]

            is_crypto_related = (
                any(kw in title_lower or kw in desc_lower for kw in crypto_keywords) or
                any(src in url_lower for src in crypto_sources)
            )

            if is_crypto_related:
                r.is_docs = False
                news_results.append(r)

        return news_results[:count]

    async def search_docs(
        self,
        project_name: str,
        max_results: int = 20,
    ) -> list[SearchResult]:
        """
        Search for project documentation specifically.

        Args:
            project_name: Name of the crypto project
            max_results: Maximum results to return

        Returns:
            List of documentation URLs
        """
        # Multiple search strategies to find docs
        queries = [
            f"{project_name} documentation",
            f"{project_name} docs",
            f"site:docs.{project_name.lower()}.com",
            f"{project_name} whitepaper",
            f"{project_name} developer docs",
        ]

        all_results: dict[str, SearchResult] = {}  # Dedupe by URL

        for query in queries:
            try:
                results = await self.search(query, count=10)
                for r in results:
                    if r.url not in all_results:
                        all_results[r.url] = r
            except Exception as e:
                logger.warning(f"Search '{query}' failed: {e}")
                continue

        # Sort: docs URLs first, then by relevance (order preserved from API)
        sorted_results = sorted(
            all_results.values(),
            key=lambda r: (not r.is_docs, 0),
        )

        return sorted_results[:max_results]

    async def find_docs_sites(
        self,
        project_name: str,
    ) -> list[str]:
        """
        Find the main documentation sites for a project.

        Returns base URLs like:
        - https://docs.eigenlayer.xyz
        - https://eigenlayer.xyz/docs

        Args:
            project_name: Name of the crypto project

        Returns:
            List of base documentation URLs, prioritized by relevance
        """
        results = await self.search_docs(project_name, max_results=30)

        # URLs to exclude (CDN, file storage, assets)
        exclude_patterns = [
            "-files.gitbook.io",  # GitBook file storage CDN
            "files.gitbook.io",
            "/assets/",
            "/images/",
            ".png", ".jpg", ".svg", ".pdf",
            "github.com",  # Code repos, not docs
            "twitter.com", "x.com",
            "medium.com",  # Blog posts
            "youtube.com",
        ]

        # Extract unique base docs URLs with scoring
        docs_candidates: dict[str, int] = {}  # url -> score
        project_lower = project_name.lower()

        for r in results:
            url = r.url.lower()

            # Skip excluded URLs
            if any(p in url for p in exclude_patterns):
                continue

            base = None
            score = 0

            # Pattern 1: docs.project.xyz (highest priority)
            if "docs." in url:
                parts = url.split("/")
                if len(parts) >= 3:
                    base = "/".join(parts[:3])
                    score = 100
                    # Boost if project name in URL
                    if project_lower in base:
                        score += 50

            # Pattern 2: project.xyz/docs
            elif "/docs" in url or "/documentation" in url:
                parts = url.split("/docs")[0].split("/documentation")[0]
                base = parts + "/docs"
                score = 80
                if project_lower in base:
                    score += 50

            # Pattern 3: gitbook (but not file storage)
            elif "gitbook.io" in url and project_lower in url:
                parts = url.split("/")
                if len(parts) >= 3:
                    base = "/".join(parts[:3])
                    score = 70

            if base:
                # Keep highest score for each base
                if base not in docs_candidates or score > docs_candidates[base]:
                    docs_candidates[base] = score

        # Sort by score (highest first)
        sorted_bases = sorted(docs_candidates.keys(), key=lambda x: docs_candidates[x], reverse=True)

        return sorted_bases

    def _is_docs_url(self, url: str) -> bool:
        """Check if URL is likely a documentation page."""
        url_lower = url.lower()
        docs_indicators = [
            "docs.",
            "/docs",
            "/documentation",
            "gitbook.io",
            "/api-reference",
            "/developers",
            "/guides",
            "/tutorials",
            "readme.io",
            "/whitepaper",
        ]
        return any(indicator in url_lower for indicator in docs_indicators)


# =============================================================================
# Convenience Functions
# =============================================================================

async def search_project_news(project: str, days: int = 7) -> list[SearchResult]:
    """Search for recent news about a project."""
    async with BraveSearchClient() as client:
        return await client.search_news(project, days=days)


async def find_project_docs(project: str) -> list[str]:
    """Find documentation sites for a project."""
    async with BraveSearchClient() as client:
        return await client.find_docs_sites(project)


# =============================================================================
# CLI Test
# =============================================================================

if __name__ == "__main__":
    async def main():
        print("=" * 70)
        print("Brave Search API Test (FREE - 2K queries/month)")
        print("=" * 70)

        async with BraveSearchClient() as client:
            # Test with 5 crypto projects
            test_projects = ["EigenLayer", "Uniswap", "Aave", "Lido", "Arbitrum"]

            for project in test_projects:
                print(f"\n[{project.upper()}]")

                # Test news search
                print(f"  News (past week):")
                try:
                    news = await client.search_news(project, days=7, count=3)
                    if news:
                        for n in news[:3]:
                            age = f" ({n.age})" if n.age else ""
                            print(f"    - {n.title[:60]}{age}")
                    else:
                        print("    No news found")
                except Exception as e:
                    print(f"    Error: {e}")

                # Test docs search
                print(f"  Docs:")
                try:
                    sites = await client.find_docs_sites(project)
                    if sites:
                        for site in sites[:3]:
                            print(f"    - {site}")
                    else:
                        print("    No docs sites found")
                except Exception as e:
                    print(f"    Error: {e}")

        print("\n" + "=" * 70)
        print("Brave Search client working!")

    asyncio.run(main())
