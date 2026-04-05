"""
Robust Web Scraper with Multiple Fallback Methods

For scraping project documentation into RAG-ready chunks.

Fallback order:
1. httpx (fastest, static pages)
2. Playwright (JS-rendered content)
3. Sitemap discovery + recursive crawl

Features:
- Automatic fallback on failure
- Content extraction (removes nav, footer, ads)
- Chunking for RAG (with overlap)
- Rate limiting
- Retry logic
"""

import asyncio
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, NavigableString

logger = logging.getLogger(__name__)

# Default headers to look like a real browser
# Note: Don't request compressed responses since httpx handles it automatically
DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "DNT": "1",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
}


@dataclass
class ScrapedDocument:
    """A scraped document ready for RAG."""
    url: str
    title: str
    content: str  # Clean text content
    html: str = ""  # Original HTML (optional)
    chunks: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    scrape_method: str = ""  # httpx, playwright, etc.

    def __repr__(self) -> str:
        return f"ScrapedDocument(url={self.url}, title={self.title[:30]}..., chunks={len(self.chunks)})"


@dataclass
class ScrapeResult:
    """Result of a scrape attempt."""
    success: bool
    content: str = ""
    html: str = ""
    title: str = ""
    error: str = ""
    method: str = ""


class WebScraper:
    """
    Robust web scraper with automatic fallback.

    Usage:
        async with WebScraper() as scraper:
            doc = await scraper.scrape("https://docs.eigenlayer.xyz/overview")
            print(doc.chunks)
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        timeout: float = 30.0,
        rate_limit: float = 1.0,  # seconds between requests
        max_retries: int = 3,
        use_playwright: bool = True,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.timeout = timeout
        self.rate_limit = rate_limit
        self.max_retries = max_retries
        self.use_playwright = use_playwright

        self._http_client: httpx.AsyncClient | None = None
        self._playwright = None
        self._browser = None
        self._last_request_time: float = 0

    async def __aenter__(self) -> "WebScraper":
        self._http_client = httpx.AsyncClient(
            timeout=self.timeout,
            headers=DEFAULT_HEADERS,
            follow_redirects=True,
        )
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._http_client:
            await self._http_client.aclose()
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()

    async def _ensure_playwright(self) -> None:
        """Lazy-load Playwright browser."""
        if self._browser is not None:
            return

        try:
            from playwright.async_api import async_playwright
            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(
                headless=True,
                args=[
                    "--disable-gpu",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-setuid-sandbox",
                ],
            )
            logger.info("Playwright browser initialized")
        except ImportError:
            logger.warning("Playwright not installed. Install with: pip install playwright && playwright install chromium")
            self.use_playwright = False
        except Exception as e:
            logger.warning(f"Playwright init failed: {e}")
            self.use_playwright = False

    async def _rate_limit_wait(self) -> None:
        """Respect rate limit between requests."""
        import time
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < self.rate_limit:
            await asyncio.sleep(self.rate_limit - elapsed)
        self._last_request_time = time.time()

    # =========================================================================
    # SCRAPING METHODS
    # =========================================================================

    async def _scrape_httpx(self, url: str) -> ScrapeResult:
        """Try scraping with httpx (fast, static content)."""
        try:
            await self._rate_limit_wait()
            response = await self._http_client.get(url)
            response.raise_for_status()

            html = response.text
            content, title = self._extract_content(html)

            # Check if content is too short (might be JS-rendered)
            if len(content) < 200:
                return ScrapeResult(
                    success=False,
                    error="Content too short, likely JS-rendered",
                    method="httpx",
                )

            return ScrapeResult(
                success=True,
                content=content,
                html=html,
                title=title,
                method="httpx",
            )

        except httpx.HTTPStatusError as e:
            return ScrapeResult(
                success=False,
                error=f"HTTP {e.response.status_code}",
                method="httpx",
            )
        except Exception as e:
            return ScrapeResult(
                success=False,
                error=str(e),
                method="httpx",
            )

    async def _scrape_playwright(self, url: str) -> ScrapeResult:
        """Scrape with Playwright (JS-rendered content)."""
        if not self.use_playwright:
            return ScrapeResult(success=False, error="Playwright disabled", method="playwright")

        try:
            await self._ensure_playwright()
            if not self._browser:
                return ScrapeResult(success=False, error="Browser not available", method="playwright")

            await self._rate_limit_wait()

            # Create context with realistic browser settings
            context = await self._browser.new_context(
                viewport={"width": 1920, "height": 1080},
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                locale="en-US",
                timezone_id="America/New_York",
            )
            page = await context.new_page()

            try:
                # Try different wait strategies
                for wait_strategy in ["domcontentloaded", "load", "commit"]:
                    try:
                        await page.goto(
                            url,
                            wait_until=wait_strategy,
                            timeout=self.timeout * 1000,
                        )
                        break
                    except Exception:
                        continue

                # Wait for content to render
                await page.wait_for_timeout(3000)

                # Try to wait for main content
                try:
                    await page.wait_for_selector("main, article, .content, .docs-content", timeout=5000)
                except Exception:
                    pass  # Selector might not exist

                # Get rendered HTML
                html = await page.content()
                content, title = self._extract_content(html)

                # If still too short, try scrolling to trigger lazy load
                if len(content) < 200:
                    await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                    await page.wait_for_timeout(2000)
                    html = await page.content()
                    content, title = self._extract_content(html)

                return ScrapeResult(
                    success=True if len(content) > 100 else False,
                    content=content,
                    html=html,
                    title=title or await page.title(),
                    method="playwright",
                    error="" if len(content) > 100 else "Content too short after rendering",
                )

            finally:
                await page.close()
                await context.close()

        except Exception as e:
            return ScrapeResult(
                success=False,
                error=str(e),
                method="playwright",
            )

    async def scrape(self, url: str) -> ScrapedDocument | None:
        """
        Scrape a URL with automatic fallback.

        Args:
            url: URL to scrape

        Returns:
            ScrapedDocument if successful, None if all methods fail
        """
        logger.info(f"Scraping: {url}")

        # Try httpx first (fastest)
        result = await self._scrape_httpx(url)
        if result.success:
            logger.debug(f"httpx success for {url}")
        else:
            logger.debug(f"httpx failed: {result.error}, trying Playwright")

            # Try Playwright
            result = await self._scrape_playwright(url)
            if result.success:
                logger.debug(f"Playwright success for {url}")
            else:
                logger.error(f"All scrape methods failed for {url}: {result.error}")
                return None

        # Create document
        doc = ScrapedDocument(
            url=url,
            title=result.title,
            content=result.content,
            html=result.html,
            scrape_method=result.method,
            metadata={
                "source_url": url,
                "domain": urlparse(url).netloc,
            },
        )

        # Chunk content
        doc.chunks = self._chunk_text(result.content)
        logger.info(f"Scraped {url}: {len(doc.content)} chars, {len(doc.chunks)} chunks")

        return doc

    async def scrape_multiple(
        self,
        urls: list[str],
        max_concurrent: int = 3,
    ) -> list[ScrapedDocument]:
        """
        Scrape multiple URLs with controlled concurrency.

        Args:
            urls: List of URLs to scrape
            max_concurrent: Max concurrent scrapes

        Returns:
            List of successfully scraped documents
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def scrape_with_semaphore(url: str) -> ScrapedDocument | None:
            async with semaphore:
                return await self.scrape(url)

        results = await asyncio.gather(
            *[scrape_with_semaphore(url) for url in urls],
            return_exceptions=True,
        )

        docs = []
        for i, result in enumerate(results):
            if isinstance(result, ScrapedDocument):
                docs.append(result)
            elif isinstance(result, Exception):
                logger.error(f"Scrape failed for {urls[i]}: {result}")

        return docs

    # =========================================================================
    # SITEMAP & CRAWLING
    # =========================================================================

    async def discover_urls_from_sitemap(self, base_url: str) -> list[str]:
        """
        Discover URLs from sitemap.xml.

        Args:
            base_url: Base URL (e.g., https://docs.eigenlayer.xyz)

        Returns:
            List of discovered URLs
        """
        sitemap_urls = [
            f"{base_url.rstrip('/')}/sitemap.xml",
            f"{base_url.rstrip('/')}/sitemap_index.xml",
            f"{base_url.rstrip('/')}/sitemap-index.xml",
        ]

        urls: set[str] = set()

        for sitemap_url in sitemap_urls:
            try:
                await self._rate_limit_wait()
                response = await self._http_client.get(sitemap_url)
                if response.status_code != 200:
                    continue

                # Parse XML
                root = ET.fromstring(response.text)

                # Handle both sitemap index and regular sitemap
                ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}

                # Check for sitemap index (contains other sitemaps)
                for sitemap in root.findall(".//sm:sitemap/sm:loc", ns):
                    sub_urls = await self.discover_urls_from_sitemap(sitemap.text)
                    urls.update(sub_urls)

                # Regular sitemap (contains page URLs)
                for url_elem in root.findall(".//sm:url/sm:loc", ns):
                    urls.add(url_elem.text)

                logger.info(f"Found {len(urls)} URLs from sitemap: {sitemap_url}")

            except Exception as e:
                logger.debug(f"Sitemap {sitemap_url} failed: {e}")
                continue

        return list(urls)

    async def crawl_docs_site(
        self,
        base_url: str,
        max_pages: int = 100,
        url_filter: str | None = None,
    ) -> list[ScrapedDocument]:
        """
        Crawl a documentation site.

        Strategy:
        1. Try sitemap first
        2. Fall back to link following from base page

        Args:
            base_url: Base docs URL
            max_pages: Maximum pages to scrape
            url_filter: Regex pattern to filter URLs (e.g., r"/docs/")

        Returns:
            List of scraped documents
        """
        logger.info(f"Crawling docs site: {base_url} (max {max_pages} pages)")

        # Try sitemap first
        urls = await self.discover_urls_from_sitemap(base_url)

        # Fall back to crawling from homepage
        if not urls:
            logger.info("No sitemap found, crawling from homepage")
            urls = await self._discover_urls_by_crawling(base_url, max_depth=3)

        # Filter URLs if pattern provided
        if url_filter:
            pattern = re.compile(url_filter)
            urls = [u for u in urls if pattern.search(u)]

        # Limit pages
        urls = urls[:max_pages]
        logger.info(f"Will scrape {len(urls)} pages")

        # Scrape all
        return await self.scrape_multiple(urls, max_concurrent=3)

    async def _discover_urls_by_crawling(
        self,
        start_url: str,
        max_depth: int = 3,
    ) -> list[str]:
        """Discover URLs by following links from start page."""
        base_domain = urlparse(start_url).netloc
        discovered: set[str] = {start_url}
        to_visit: list[tuple[str, int]] = [(start_url, 0)]  # (url, depth)
        visited: set[str] = set()

        while to_visit and len(discovered) < 500:  # Hard limit
            url, depth = to_visit.pop(0)
            if url in visited or depth > max_depth:
                continue
            visited.add(url)

            try:
                await self._rate_limit_wait()
                response = await self._http_client.get(url)
                if response.status_code != 200:
                    continue

                soup = BeautifulSoup(response.text, "html.parser")

                for link in soup.find_all("a", href=True):
                    href = link["href"]
                    full_url = urljoin(url, href)

                    # Only same domain
                    if urlparse(full_url).netloc != base_domain:
                        continue

                    # Skip anchors, files, etc.
                    if any(x in full_url for x in ["#", ".pdf", ".png", ".jpg", ".svg", "mailto:", "javascript:"]):
                        continue

                    # Clean URL (remove query params)
                    full_url = full_url.split("?")[0].split("#")[0]

                    if full_url not in discovered:
                        discovered.add(full_url)
                        to_visit.append((full_url, depth + 1))

            except Exception as e:
                logger.debug(f"Crawl error for {url}: {e}")
                continue

        return list(discovered)

    # =========================================================================
    # CONTENT EXTRACTION & CHUNKING
    # =========================================================================

    def _extract_content(self, html: str) -> tuple[str, str]:
        """
        Extract main content from HTML, removing boilerplate.

        Returns:
            Tuple of (clean_text, title)
        """
        soup = BeautifulSoup(html, "html.parser")

        # Get title
        title = ""
        if soup.title:
            title = soup.title.string or ""
        elif soup.find("h1"):
            title = soup.find("h1").get_text(strip=True)

        # Remove unwanted elements
        for tag in soup.find_all([
            "script", "style", "nav", "header", "footer", "aside",
            "noscript", "iframe", "form", "button", "input",
            "svg", "path", "img",
        ]):
            tag.decompose()

        # Remove elements by class/id patterns (common boilerplate)
        # Be careful not to match too broadly - only match classes that ARE the boilerplate
        boilerplate_classes = [
            "navbar", "nav-bar", "site-nav", "main-nav", "top-nav",
            "site-footer", "main-footer", "page-footer",
            "site-header", "main-header", "page-header",
            "sidebar", "side-bar",
            "cookie-banner", "cookie-consent", "cookie-notice",
            "social-links", "social-share",
            "comments", "comment-section",
            "related-posts", "recommended",
            "advertisement", "ad-container", "ad-wrapper",
            "signup-form", "newsletter-signup",
            "popup", "modal",
        ]

        for class_name in boilerplate_classes:
            for elem in soup.find_all(class_=re.compile(f"^{class_name}$|\\b{class_name}\\b", re.I)):
                # Don't remove body or main content areas
                if elem.name not in ["body", "html", "main", "article"]:
                    elem.decompose()

        # Try to find main content area
        main_content = None
        for selector in ["main", "article", "[role='main']", ".content", ".docs-content", "#content", ".markdown-body", ".page-content"]:
            main_content = soup.select_one(selector)
            if main_content:
                break

        # Fall back to body
        if not main_content:
            main_content = soup.body or soup

        # Simple and robust text extraction
        # Get all text with proper spacing between block elements
        text = main_content.get_text(separator="\n", strip=True)

        # Clean up whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" {2,}", " ", text)
        text = text.strip()

        return text, title

    def _chunk_text(self, text: str) -> list[str]:
        """
        Split text into overlapping chunks for RAG.

        Args:
            text: Text to chunk

        Returns:
            List of text chunks
        """
        if not text:
            return []

        chunks = []

        # Split by paragraphs first
        paragraphs = text.split("\n\n")

        current_chunk = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # If adding this paragraph exceeds chunk size
            if len(current_chunk) + len(para) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())

                    # Start new chunk with overlap
                    words = current_chunk.split()
                    overlap_words = words[-self.chunk_overlap // 5:] if len(words) > self.chunk_overlap // 5 else []
                    current_chunk = " ".join(overlap_words) + " " + para
                else:
                    # Paragraph itself is larger than chunk size
                    # Split by sentences
                    sentences = re.split(r"(?<=[.!?])\s+", para)
                    for sent in sentences:
                        if len(current_chunk) + len(sent) > self.chunk_size:
                            if current_chunk:
                                chunks.append(current_chunk.strip())
                            current_chunk = sent
                        else:
                            current_chunk += " " + sent
            else:
                current_chunk += "\n\n" + para

        # Don't forget last chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks


# =============================================================================
# CLI Test
# =============================================================================

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    async def main():
        url = sys.argv[1] if len(sys.argv) > 1 else "https://docs.eigenlayer.xyz"

        print(f"Testing scraper on: {url}")

        async with WebScraper(chunk_size=800, chunk_overlap=100) as scraper:
            # Test single page
            doc = await scraper.scrape(url)
            if doc:
                print(f"\n[SUCCESS] Scraped: {doc.title}")
                print(f"  Method: {doc.scrape_method}")
                print(f"  Content: {len(doc.content)} chars")
                print(f"  Chunks: {len(doc.chunks)}")
                print(f"\n  First chunk preview:")
                print(f"  {doc.chunks[0][:300]}..." if doc.chunks else "  (no chunks)")
            else:
                print(f"\n[FAILED] Could not scrape {url}")

    asyncio.run(main())
