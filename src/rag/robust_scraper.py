"""
Robust Documentation Scraper
- Platform detection (Docusaurus, GitBook, ReadTheDocs, Mintlify, etc.)
- Cloudflare/bot protection bypass with Playwright
- Sitemap-first strategy for 100% coverage
- Retry queue with exponential backoff
- Coverage verification and reporting
"""

import asyncio
import hashlib
import re
import json
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse
from typing import Optional, Literal
import logging

import httpx
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class ScrapedPage:
    url: str
    title: str
    text: str
    project: str
    platform: str
    scraped_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class ScrapeResult:
    project: str
    base_url: str
    platform: str
    total_expected: int
    total_scraped: int
    total_failed: int
    coverage_percent: float
    pages: list[ScrapedPage]
    failed_urls: list[str]
    duration_seconds: float


# ============================================================================
# Platform Detection
# ============================================================================

PLATFORM_SIGNATURES = {
    "docusaurus": {
        "markers": ["docusaurus", "docs-page", "docsearch", "@docusaurus"],
        "html_markers": ['docusaurus', 'plugin-docs', 'docs-wrapper', '__docusaurus'],
        "nav_selector": ".menu__list a, .sidebar-nav a, nav.menu a, .theme-doc-sidebar a",
        "content_selector": "article, .markdown, main .container, [class*='docMainContainer'], .theme-doc-markdown",
        "requires_js": True,  # Docusaurus v3 uses client-side hydration
    },
    "gitbook": {
        "markers": ["gitbook.io", "app.gitbook.com", "gitbook"],
        "html_markers": ["gitbook", "gb-root"],
        "nav_selector": "[data-testid='page.desktopTableOfContents'] a, .sidebar a, nav a",
        "content_selector": "[data-testid='page.contentEditor'], .page-body, main",
    },
    "readthedocs": {
        "markers": ["readthedocs.io", "readthedocs.org", "rtd"],
        "html_markers": ["readthedocs", "sphinx"],
        "nav_selector": ".toctree-wrapper a, .wy-menu a, nav.wy-nav-side a",
        "content_selector": "[role='main'], .document, .body",
    },
    "mintlify": {
        "markers": ["mintlify.app", "mintlify"],
        "html_markers": ["mintlify", "__MINTLIFY"],
        "nav_selector": "[data-radix-collection-item], nav a, .sidebar a",
        "content_selector": "article, main, .prose",
    },
    "nextra": {
        "markers": ["nextra"],
        "html_markers": ["nextra", "_next"],
        "nav_selector": "nav a, aside a, .nextra-sidebar a",
        "content_selector": "article, main, .nextra-content",
    },
    "vitepress": {
        "markers": ["vitepress"],
        "html_markers": ["vitepress", ".vp-doc"],
        "nav_selector": ".VPSidebar a, .sidebar a, nav a",
        "content_selector": ".vp-doc, main, article",
    },
}

DEFAULT_SELECTORS = {
    "nav_selector": "nav a, aside a, .sidebar a, .menu a, [class*='sidebar'] a, [class*='nav'] a",
    "content_selector": "main, article, .content, .markdown, .prose, [role='main'], #content",
}


def detect_platform(html: str, url: str) -> tuple[str, dict, bool]:
    """Detect documentation platform from HTML and URL.

    Returns: (platform_name, config, requires_js)
    """
    html_lower = html.lower()
    url_lower = url.lower()

    for platform, config in PLATFORM_SIGNATURES.items():
        # Check URL markers
        if any(marker in url_lower for marker in config["markers"]):
            requires_js = config.get("requires_js", False)
            logger.info(f"Detected platform: {platform} (URL match), requires_js={requires_js}")
            return platform, config, requires_js

        # Check HTML markers
        if any(marker in html_lower for marker in config["html_markers"]):
            requires_js = config.get("requires_js", False)
            logger.info(f"Detected platform: {platform} (HTML match), requires_js={requires_js}")
            return platform, config, requires_js

    # Check for signs of client-side rendering
    requires_js = False
    if 'data-has-hydrated="false"' in html_lower:
        requires_js = True
        logger.info("Detected client-side hydration, requires JS")
    elif '<div id="root"></div>' in html_lower or '<div id="app"></div>' in html_lower:
        requires_js = True
        logger.info("Detected SPA mount point, requires JS")

    logger.info("Platform not detected, using generic selectors")
    return "generic", DEFAULT_SELECTORS, requires_js


# ============================================================================
# Sitemap Discovery
# ============================================================================

async def discover_sitemap(client: httpx.AsyncClient, base_url: str) -> list[str]:
    """Discover and parse sitemap URLs."""
    parsed = urlparse(base_url)
    base = f"{parsed.scheme}://{parsed.netloc}"

    sitemap_locations = [
        f"{base}/sitemap.xml",
        f"{base}/sitemap_index.xml",
        f"{base}/sitemap-0.xml",
        f"{base}/docs/sitemap.xml",
    ]

    # Check robots.txt for sitemap
    try:
        robots_resp = await client.get(f"{base}/robots.txt", timeout=10)
        if robots_resp.status_code == 200:
            for line in robots_resp.text.split("\n"):
                if line.lower().startswith("sitemap:"):
                    sitemap_url = line.split(":", 1)[1].strip()
                    if sitemap_url not in sitemap_locations:
                        sitemap_locations.insert(0, sitemap_url)
    except Exception:
        pass

    all_urls = set()

    for sitemap_url in sitemap_locations:
        try:
            resp = await client.get(sitemap_url, timeout=15)
            if resp.status_code == 200 and "xml" in resp.headers.get("content-type", ""):
                urls = parse_sitemap_xml(resp.text, base)
                if urls:
                    logger.info(f"Found {len(urls)} URLs in {sitemap_url}")
                    all_urls.update(urls)
        except Exception:
            continue

    return list(all_urls)


async def discover_sitemap_stealth(stealth: "StealthHTTPScraper", base_url: str) -> list[str]:
    """Discover and parse sitemap URLs using stealth HTTP (curl_cffi)."""
    parsed = urlparse(base_url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    path = parsed.path.rstrip('/') or ''

    # Build sitemap locations - check both root and path-specific locations
    sitemap_locations = []

    # If there's a path, prioritize path-specific sitemaps (e.g., GitBook spaces)
    if path and path != '/':
        sitemap_locations.extend([
            f"{base}{path}/sitemap.xml",
            f"{base}{path}/sitemap-pages.xml",  # GitBook specific
            f"{base}{path}/sitemap_index.xml",
        ])

    # Root sitemaps
    sitemap_locations.extend([
        f"{base}/sitemap.xml",
        f"{base}/sitemap_index.xml",
        f"{base}/sitemap-0.xml",
        f"{base}/docs/sitemap.xml",
    ])

    # Check robots.txt for sitemap
    try:
        robots_text, status = await stealth.fetch(f"{base}/robots.txt", timeout=10)
        if status == 200:
            for line in robots_text.split("\n"):
                if line.lower().startswith("sitemap:"):
                    sitemap_url = line.split(":", 1)[1].strip()
                    if sitemap_url not in sitemap_locations:
                        sitemap_locations.insert(0, sitemap_url)
    except Exception:
        pass

    all_urls = set()
    found_child_sitemaps = []

    for sitemap_url in sitemap_locations:
        try:
            xml_text, status = await stealth.fetch(sitemap_url, timeout=15)
            if status == 200 and xml_text and "<" in xml_text:
                urls = parse_sitemap_xml(xml_text, base)
                if urls:
                    # Check if these are child sitemaps (ending in .xml)
                    for url in urls:
                        if url.endswith('.xml') and 'sitemap' in url.lower():
                            found_child_sitemaps.append(url)
                        else:
                            all_urls.add(url)
                    if urls:
                        logger.info(f"Found {len(urls)} URLs in {sitemap_url}")
        except Exception:
            continue

    # Fetch child sitemaps (sitemap index pattern)
    for child_sitemap in found_child_sitemaps:
        if child_sitemap in sitemap_locations:
            continue
        try:
            xml_text, status = await stealth.fetch(child_sitemap, timeout=15)
            if status == 200 and xml_text and "<" in xml_text:
                urls = parse_sitemap_xml(xml_text, base)
                # Filter out sitemaps, keep only page URLs
                page_urls = [u for u in urls if not (u.endswith('.xml') and 'sitemap' in u.lower())]
                if page_urls:
                    logger.info(f"Found {len(page_urls)} URLs in child sitemap {child_sitemap}")
                    all_urls.update(page_urls)
        except Exception:
            continue

    return list(all_urls)


def parse_sitemap_xml(xml_content: str, base_url: str) -> list[str]:
    """Parse sitemap XML and extract URLs."""
    urls: list[str] = []
    if not xml_content:
        return urls

    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError:
        return urls

    # Handle XML namespaces (common in sitemaps)
    namespace = ""
    if root.tag.startswith("{"):
        namespace = root.tag.split("}", 1)[0] + "}"

    # Handle sitemap index: <sitemapindex><sitemap><loc>...</loc>
    for loc in root.findall(f".//{namespace}sitemap/{namespace}loc"):
        if loc.text:
            urls.append(loc.text.strip())

    # Handle regular sitemap: <urlset><url><loc>...</loc>
    for loc in root.findall(f".//{namespace}url/{namespace}loc"):
        if not loc.text:
            continue
        url = loc.text.strip()
        if is_doc_url(url, base_url):
            urls.append(url)

    return urls


def is_doc_url(url: str, base_url: str, allowed_domains: list[str] = None) -> bool:
    """Check if URL is likely a documentation page."""
    parsed_base = urlparse(base_url)
    parsed_url = urlparse(url)

    # Check domain - allow base domain and any explicitly allowed domains
    allowed = [parsed_base.netloc]
    if allowed_domains:
        allowed.extend(allowed_domains)

    if parsed_url.netloc not in allowed:
        return False

    # Skip non-doc URLs
    skip_patterns = [
        '/api/', '/assets/', '/images/', '/static/', '/fonts/',
        '.png', '.jpg', '.svg', '.pdf', '.css', '.js', '.ico',
        '/twitter', '/discord', '/github', '/telegram',
        'mailto:', 'javascript:', '#',
        '/search', '/404', '/500',
    ]

    url_lower = url.lower()
    return not any(p in url_lower for p in skip_patterns)


# ============================================================================
# Content Extraction
# ============================================================================

def extract_content(soup: BeautifulSoup, platform_config: dict) -> tuple[str, str]:
    """Extract main content and title from page."""
    # Make a copy to avoid modifying original
    soup = BeautifulSoup(str(soup), 'html.parser')

    # Remove noise elements
    # Note: Avoid overly broad selectors like [class*="sidebar"] which can match
    # theme classes on html/body (e.g., "sidebar-default") and destroy everything
    noise_selectors = [
        'script', 'style', 'nav', 'footer', 'header', 'noscript', 'iframe',
        '[class*="cookie"]', '[class*="banner"]', '[class*="popup"]',
        '[class*="modal"]',
        '[role="navigation"]', '[role="banner"]', '[aria-label="breadcrumb"]',
        # More specific sidebar/menu selectors - avoid matching theme classes
        'aside.sidebar', 'div.sidebar', '.sidebar-nav', '.sidebar-menu',
        'aside.menu', 'div.menu-container', '.nav-menu',
    ]

    # Elements that should never be decomposed (contain the whole document)
    protected_tags = {'html', 'body', 'head'}

    for selector in noise_selectors:
        try:
            for tag in soup.select(selector):
                # Don't decompose critical structural elements
                if tag.name in protected_tags:
                    continue
                tag.decompose()
        except Exception:
            continue

    # Get title - try multiple methods
    title = ""
    title_candidates = [
        soup.find('h1'),
        soup.find('meta', {'property': 'og:title'}),
        soup.title,
    ]

    for candidate in title_candidates:
        if candidate:
            if hasattr(candidate, 'get') and candidate.get('content'):
                title = candidate.get('content')
            elif hasattr(candidate, 'string') and candidate.string:
                title = str(candidate.string)
            elif hasattr(candidate, 'get_text'):
                title = candidate.get_text(strip=True)
            if title:
                break

    # Try multiple content selectors
    content = None
    content_selectors = [
        # Platform-specific
        platform_config.get("content_selector", ""),
        # Generic selectors
        "main article",
        "main .content",
        "main",
        "article",
        ".content",
        ".markdown",
        ".prose",
        "[role='main']",
        "#content",
        ".page-content",
        ".doc-content",
        "[class*='content']",
        "[class*='article']",
        "body",
    ]

    for selector in content_selectors:
        if not selector:
            continue
        for single_selector in selector.split(", "):
            try:
                content = soup.select_one(single_selector.strip())
                if content:
                    text = content.get_text(strip=True)
                    # Must have meaningful content
                    if len(text) > 200 and len(text.split()) > 30:
                        break
                    content = None
            except Exception:
                continue
        if content:
            break

    # Final fallback to body
    if not content:
        content = soup.body

    if not content:
        return "", title.strip()

    # Convert code blocks to markdown format before text extraction
    for pre in content.find_all('pre'):
        code = pre.find('code')
        if code:
            # Try to detect language from class (e.g., "language-javascript")
            lang = ""
            classes = code.get('class', [])
            for cls in classes:
                if cls.startswith('language-'):
                    lang = cls.replace('language-', '')
                    break
            code_text = code.get_text()
            # Replace the pre tag with markdown code block
            pre.replace_with(f"\n```{lang}\n{code_text}\n```\n")
        else:
            code_text = pre.get_text()
            pre.replace_with(f"\n```\n{code_text}\n```\n")

    # Also handle inline code
    for code in content.find_all('code'):
        # Skip if already processed (inside pre)
        if code.parent and code.parent.name == 'pre':
            continue
        code_text = code.get_text()
        code.replace_with(f"`{code_text}`")

    # Get text with structure
    text = content.get_text(separator='\n', strip=True)

    # Clean up
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)

    # Remove common boilerplate
    boilerplate = [
        'skip to content', 'table of contents', 'on this page',
        'copy link', 'edit this page', 'suggest edits',
    ]
    lines = text.split('\n')
    filtered_lines = [l for l in lines if not any(b in l.lower() for b in boilerplate)]
    text = '\n'.join(filtered_lines)

    return text.strip(), title.strip()


def extract_links(soup: BeautifulSoup, base_url: str, platform_config: dict, allowed_domains: list[str] = None) -> list[str]:
    """Extract documentation links from page."""
    links = set()
    parsed_base = urlparse(base_url)

    # Build allowed domain list
    domains = [parsed_base.netloc]
    if allowed_domains:
        domains.extend(allowed_domains)

    # Try platform-specific nav selector first
    nav_selector = platform_config.get("nav_selector", DEFAULT_SELECTORS["nav_selector"])

    nav_links = []
    for selector in nav_selector.split(", "):
        try:
            nav_links.extend(soup.select(selector.strip()))
        except Exception:
            continue

    # Also get all links as fallback
    all_links = soup.find_all('a', href=True)

    for a in nav_links + all_links:
        href = a.get('href', '')
        if not href:
            continue

        # Make absolute
        full_url = urljoin(base_url, href)
        parsed = urlparse(full_url)

        # Normalize (remove fragment, trailing slash)
        clean_url = urlunparse((
            parsed.scheme,
            parsed.netloc,
            parsed.path.rstrip('/') or '/',
            '', '', ''
        ))

        if is_doc_url(clean_url, base_url, allowed_domains) and parsed.netloc in domains:
            links.add(clean_url)

    return list(links)


# ============================================================================
# HTTP Scraper (Fast Path)
# ============================================================================

class HTTPScraper:
    """Fast HTTP-based scraper for sites without JS/protection."""

    def __init__(self):
        self.client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self):
        self.client = httpx.AsyncClient(
            follow_redirects=True,
            timeout=30.0,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.5",
                # Don't request compressed - httpx doesn't auto-decompress
                "DNT": "1",
                "Connection": "keep-alive",
                "Upgrade-Insecure-Requests": "1",
            }
        )
        return self

    async def __aexit__(self, *args):
        if self.client:
            await self.client.aclose()

    async def fetch(self, url: str) -> tuple[str, int]:
        """Fetch URL and return (html, status_code)."""
        try:
            resp = await self.client.get(url)
            return resp.text, resp.status_code
        except Exception as e:
            logger.warning(f"HTTP fetch failed for {url}: {e}")
            return "", 0

    def needs_browser(self, html: str, status_code: int) -> bool:
        """Check if we need to switch to browser-based scraping."""
        if status_code == 403:
            return True
        if status_code == 503:
            return True

        # Cloudflare challenge detection
        cf_markers = [
            "cf-browser-verification",
            "cloudflare",
            "challenge-platform",
            "ray id",
            "ddos-guard",
            "checking your browser",
            "please wait while we verify",
            "just a moment",
        ]
        html_lower = html.lower()
        return any(marker in html_lower for marker in cf_markers)


# ============================================================================
# Stealth HTTP Scraper (curl_cffi - TLS Fingerprint Bypass)
# ============================================================================

class StealthHTTPScraper:
    """
    Stealth HTTP scraper using curl_cffi for TLS fingerprint impersonation.
    This bypasses Cloudflare and other bot detection that check TLS signatures.
    """

    def __init__(self, impersonate: str = "chrome120"):
        self.impersonate = impersonate
        self.session = None
        self._httpx: httpx.AsyncClient | None = None

    async def __aenter__(self):
        try:
            from curl_cffi.requests import AsyncSession

            self.session = AsyncSession(impersonate=self.impersonate)
        except ImportError:
            # Optional dependency: degrade gracefully to regular httpx.
            self._httpx = httpx.AsyncClient(
                follow_redirects=True,
                timeout=30.0,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                    )
                },
            )
        return self

    async def __aexit__(self, *args):
        if self.session:
            await self.session.close()
        if self._httpx:
            await self._httpx.aclose()

    async def fetch(self, url: str, timeout: int = 30) -> tuple[str, int]:
        """Fetch URL with Chrome TLS fingerprint."""
        try:
            if self.session is not None:
                resp = await self.session.get(
                    url,
                    timeout=timeout,
                    allow_redirects=True,
                )
                return resp.text, resp.status_code

            if self._httpx is None:
                raise RuntimeError("No HTTP client available")

            resp = await self._httpx.get(url, timeout=timeout)
            return resp.text, resp.status_code
        except Exception as e:
            logger.warning(f"Stealth HTTP fetch failed for {url}: {e}")
            return "", 0

    def needs_browser(self, html: str, status_code: int) -> bool:
        """Check if we still need browser (actual challenge page, not just CF scripts)."""
        if status_code in (403, 503):
            return True

        if not html or len(html) < 500:
            return True

        html_lower = html.lower()

        # Check for actual Cloudflare CHALLENGE PAGE (not just CF scripts on normal pages)
        # These indicate we're blocked, not just that CF is present
        challenge_page_markers = [
            "cf-browser-verification",     # Actual verification element
            "checking your browser",       # Challenge text
            "please wait while we verify", # Challenge text
            "please turn javascript on",   # JS required challenge
            "enable javascript and cookies", # Challenge text
        ]

        if any(marker in html_lower for marker in challenge_page_markers):
            return True

        # "Just a moment" is too generic - only trigger if page is mostly empty
        if "just a moment" in html_lower and len(html) < 5000:
            return True

        # Note: "challenge-platform" is a script URL on ALL Cloudflare sites
        # It's NOT an indicator of being blocked - ignore it

        # Note: "data-has-hydrated=false" just means client-side hydration pending
        # If we got actual content, the server rendered it - we don't need browser

        return False

    def is_cloudflare_blocked(self, html: str, status_code: int) -> bool:
        """Check if Cloudflare is actively blocking us."""
        if status_code in (403, 503):
            cf_markers = ["cloudflare", "ray id", "cf-browser"]
            return any(m in html.lower() for m in cf_markers)
        return False


# ============================================================================
# Playwright Scraper (Slow Path - for protected sites)
# ============================================================================

class PlaywrightScraper:
    """Browser-based scraper for JS-heavy and protected sites."""

    def __init__(self, headless: bool = True):
        self.browser = None
        self.context = None
        self.page = None
        self._initialized = False
        self.headless = headless

    async def __aenter__(self):
        await self._init_browser()
        return self

    async def _init_browser(self):
        if self._initialized:
            return

        try:
            from playwright.async_api import async_playwright
            self.playwright = await async_playwright().start()

            # Launch with comprehensive stealth settings
            self.browser = await self.playwright.chromium.launch(
                headless=self.headless,
                args=[
                    '--disable-blink-features=AutomationControlled',
                    '--disable-dev-shm-usage',
                    '--no-sandbox',
                    '--disable-web-security',
                    '--disable-features=IsolateOrigins,site-per-process',
                    '--disable-infobars',
                    '--window-size=1920,1080',
                    '--start-maximized',
                    '--disable-extensions',
                    '--disable-plugins-discovery',
                    '--disable-setuid-sandbox',
                ]
            )

            # Create context with realistic fingerprint
            self.context = await self.browser.new_context(
                viewport={'width': 1920, 'height': 1080},
                user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36',
                locale='en-US',
                timezone_id='America/New_York',
                color_scheme='light',
                java_script_enabled=True,
                bypass_csp=True,
                ignore_https_errors=True,
                extra_http_headers={
                    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8',
                    'Accept-Language': 'en-US,en;q=0.9',
                    'Accept-Encoding': 'gzip, deflate, br',
                    'Connection': 'keep-alive',
                    'Upgrade-Insecure-Requests': '1',
                    'Sec-Fetch-Dest': 'document',
                    'Sec-Fetch-Mode': 'navigate',
                    'Sec-Fetch-Site': 'none',
                    'Sec-Fetch-User': '?1',
                    'sec-ch-ua': '"Chromium";v="122", "Not(A:Brand";v="24", "Google Chrome";v="122"',
                    'sec-ch-ua-mobile': '?0',
                    'sec-ch-ua-platform': '"Windows"',
                },
            )

            # Apply comprehensive stealth scripts
            await self.context.add_init_script("""
                // Override webdriver detection
                Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
                delete navigator.__proto__.webdriver;

                // Override plugins with realistic values
                Object.defineProperty(navigator, 'plugins', {
                    get: () => {
                        const plugins = [
                            { name: 'Chrome PDF Plugin', filename: 'internal-pdf-viewer' },
                            { name: 'Chrome PDF Viewer', filename: 'mhjfbmdgcfjbbpaeojofohoefgiehjai' },
                            { name: 'Native Client', filename: 'internal-nacl-plugin' },
                        ];
                        plugins.length = 3;
                        return plugins;
                    },
                });

                // Override languages
                Object.defineProperty(navigator, 'languages', {
                    get: () => ['en-US', 'en'],
                });

                // Chrome specific
                window.chrome = {
                    runtime: {},
                    loadTimes: function() {},
                    csi: function() {},
                    app: {},
                };

                // Override permissions
                const originalQuery = window.navigator.permissions.query;
                window.navigator.permissions.query = (parameters) => (
                    parameters.name === 'notifications' ?
                    Promise.resolve({ state: Notification.permission }) :
                    originalQuery(parameters)
                );

                // Hide automation indicators
                Object.defineProperty(navigator, 'maxTouchPoints', { get: () => 0 });
                Object.defineProperty(navigator, 'platform', { get: () => 'Win32' });
                Object.defineProperty(navigator, 'productSub', { get: () => '20030107' });
                Object.defineProperty(navigator, 'vendor', { get: () => 'Google Inc.' });

                // WebGL fingerprint
                const getParameter = WebGLRenderingContext.prototype.getParameter;
                WebGLRenderingContext.prototype.getParameter = function(parameter) {
                    if (parameter === 37445) return 'Intel Inc.';
                    if (parameter === 37446) return 'Intel Iris OpenGL Engine';
                    return getParameter.call(this, parameter);
                };
            """)

            self.page = await self.context.new_page()
            self._initialized = True

        except ImportError:
            logger.error("Playwright not installed. Run: pip install playwright && playwright install chromium")
            raise

    async def __aexit__(self, *args):
        if self.browser:
            await self.browser.close()
        if hasattr(self, 'playwright'):
            await self.playwright.stop()
        self._initialized = False

    async def fetch(self, url: str, wait_time: float = 2.0) -> tuple[str, int]:
        """Fetch URL using browser and return (html, status_code)."""
        if not self._initialized:
            await self._init_browser()

        try:
            response = await self.page.goto(url, wait_until='domcontentloaded', timeout=15000)

            # Wait for Cloudflare challenge to resolve
            html = await self.page.content()
            max_cf_wait = 10  # seconds

            cf_markers = ['just a moment', 'checking your browser', 'cf-browser-verification', 'challenge-platform']

            for _ in range(max_cf_wait):
                html_lower = html.lower()
                if not any(marker in html_lower for marker in cf_markers):
                    break
                logger.debug("Waiting for Cloudflare challenge to resolve...")
                await asyncio.sleep(1.0)
                html = await self.page.content()

            # Additional wait for JS rendering
            await asyncio.sleep(wait_time)

            # Try to wait for main content
            for selector in ['main', 'article', '.content', '[class*="docs"]', '#__docusaurus', '.theme-doc-markdown']:
                try:
                    await self.page.wait_for_selector(selector, timeout=5000)
                    break
                except Exception:
                    continue

            html = await self.page.content()
            status = response.status if response else 200

            # Check if still on Cloudflare page
            html_lower = html.lower()
            if any(marker in html_lower for marker in cf_markers):
                logger.warning(f"Cloudflare challenge not resolved for {url}")
                return "", 403

            # Verify we got real content
            if len(html) > 2000:
                return html, status

            return "", 0

        except Exception as e:
            logger.warning(f"Playwright fetch failed for {url}: {e}")
            return "", 0

    async def extract_nav_links(self, base_url: str) -> list[str]:
        """Extract navigation links using JavaScript in browser context."""
        try:
            # Wait a bit for navigation to fully load
            await asyncio.sleep(1.0)

            # Execute JS to find all nav links
            links = await self.page.evaluate("""
                () => {
                    const links = new Set();
                    const baseHost = window.location.hostname;

                    // Find sidebar/nav links
                    const selectors = [
                        'nav a[href]',
                        '.sidebar a[href]',
                        '.menu a[href]',
                        '[class*="sidebar"] a[href]',
                        '[class*="nav"] a[href]',
                        '[class*="toc"] a[href]',
                        'aside a[href]',
                    ];

                    selectors.forEach(selector => {
                        document.querySelectorAll(selector).forEach(a => {
                            const href = a.href;
                            if (href && href.includes(baseHost) && !href.includes('#')) {
                                links.add(href);
                            }
                        });
                    });

                    return Array.from(links);
                }
            """)

            logger.info(f"Extracted {len(links)} nav links from browser")
            return links

        except Exception as e:
            logger.warning(f"Failed to extract nav links: {e}")
            return []

    async def click_and_wait(self, selector: str, wait_time: float = 2.0) -> bool:
        """Click element and wait for navigation."""
        try:
            await self.page.click(selector)
            await asyncio.sleep(wait_time)
            return True
        except Exception:
            return False


# ============================================================================
# Main Scraper Orchestrator
# ============================================================================

class RobustDocScraper:
    """
    Robust documentation scraper with automatic fallback.

    Usage:
        scraper = RobustDocScraper()
        result = await scraper.scrape("https://docs.example.com", "example")
    """

    def __init__(
        self,
        max_pages: int = 0,  # 0 = unlimited, full coverage by default
        delay_range: tuple[float, float] = (0.5, 1.5),
        max_retries: int = 3,
        use_browser: bool = True,
    ):
        self.max_pages = max_pages
        self.delay_range = delay_range
        self.max_retries = max_retries
        self.use_browser = use_browser

        self.visited: set[str] = set()
        self.failed: set[str] = set()
        self.pages: list[ScrapedPage] = []
        self.platform: str = "generic"
        self.platform_config: dict = DEFAULT_SELECTORS
        self.base_domain: str = ""
        self.allowed_domains: list[str] = []

    async def scrape(self, start_url: str, project: str) -> ScrapeResult:
        """
        Scrape documentation site starting from start_url.

        Args:
            start_url: Documentation home page URL
            project: Project name for metadata

        Returns:
            ScrapeResult with all scraped pages and coverage stats
        """
        start_time = datetime.now()
        self.visited.clear()
        self.failed.clear()
        self.pages.clear()

        # Normalize start URL
        start_url = start_url.rstrip('/')
        self.base_domain = urlparse(start_url).netloc

        logger.info(f"Starting scrape of {project} from {start_url}")

        # Phase 1: Initial fetch with stealth HTTP (TLS fingerprint bypass)
        stealth_success = False
        async with StealthHTTPScraper() as stealth:
            html, status = await stealth.fetch(start_url)

            # Check if stealth HTTP got valid content
            if status == 200 and html and len(html) > 1000:
                # Check for meaningful content (not just challenge page)
                if not stealth.needs_browser(html, status):
                    stealth_success = True
                    logger.info("Stealth HTTP (TLS fingerprint bypass) succeeded!")

        # Detect platform
        self.platform, self.platform_config, requires_js = detect_platform(html, start_url)

        # Decision: Use stealth HTTP if it succeeded, otherwise fall back to Playwright
        if stealth_success:
            # Stealth HTTP got valid content - no need for browser even if platform "requires JS"
            # The TLS fingerprint impersonation already got us the server-rendered content
            scraper_type = "http"
            logger.info(f"Using stealth HTTP for {self.platform} (TLS bypass worked)")
        elif self.use_browser:
            # Stealth HTTP failed or got challenge page - need real browser
            logger.info(f"Stealth HTTP failed, switching to Playwright")
            scraper_type = "playwright"
            try:
                # For browser mode, get actual domain after redirects
                async with PlaywrightScraper() as browser:
                    await browser.page.goto(start_url, wait_until='domcontentloaded', timeout=15000)
                    actual_url = browser.page.url
                    redirect_domain = urlparse(actual_url).netloc

                    # If redirected to different domain, allow both
                    if redirect_domain != self.base_domain:
                        self.allowed_domains = [self.base_domain, redirect_domain]
                        self.base_domain = redirect_domain
                        logger.info(f"Redirect detected: allowing domains {self.allowed_domains}")

                    # Get initial page content for platform detection
                    html = await browser.page.content()
                    self.platform, self.platform_config, _ = detect_platform(html, actual_url)
            except ImportError:
                logger.warning("Playwright not available; continuing with HTTP-only scraping")
                scraper_type = "http"
        else:
            scraper_type = "http"

        # Phase 2: Discover all URLs (sitemap preferred, fallback to nav crawl)
        expected_urls = set()
        async with StealthHTTPScraper() as stealth:
            sitemap_urls = await discover_sitemap_stealth(stealth, start_url)
            if sitemap_urls:
                logger.info(f"Found {len(sitemap_urls)} URLs from sitemap")
                expected_urls.update(sitemap_urls)
            else:
                # No sitemap - extract navigation links from homepage
                logger.info("No sitemap found, extracting navigation links...")
                nav_urls = await self._extract_nav_links_stealth(stealth, start_url, html)
                if nav_urls:
                    logger.info(f"Found {len(nav_urls)} URLs from navigation")
                    expected_urls.update(nav_urls)

        # Always include start URL
        expected_urls.add(start_url)

        # Phase 3: Crawl
        if scraper_type == "playwright":
            await self._crawl_with_playwright(start_url, project, expected_urls)
        else:
            await self._crawl_with_http(start_url, project, expected_urls)

        # Phase 4: Retry failed URLs with browser if we used HTTP
        if self.failed and scraper_type == "http" and self.use_browser:
            logger.info(f"Retrying {len(self.failed)} failed URLs with Playwright")
            failed_copy = list(self.failed)
            self.failed.clear()
            try:
                await self._retry_with_playwright(failed_copy, project)
            except ImportError:
                logger.warning("Playwright not available; skipping browser retries")

        # Calculate stats
        duration = (datetime.now() - start_time).total_seconds()
        total_expected = max(len(expected_urls), len(self.visited))
        coverage = (len(self.pages) / total_expected * 100) if total_expected > 0 else 0

        result = ScrapeResult(
            project=project,
            base_url=start_url,
            platform=self.platform,
            total_expected=total_expected,
            total_scraped=len(self.pages),
            total_failed=len(self.failed),
            coverage_percent=round(coverage, 1),
            pages=self.pages,
            failed_urls=list(self.failed),
            duration_seconds=round(duration, 1),
        )

        logger.info(f"Scrape complete: {result.total_scraped}/{result.total_expected} pages "
                   f"({result.coverage_percent}%) in {result.duration_seconds}s")

        return result

    async def _extract_nav_links_stealth(
        self,
        stealth: "StealthHTTPScraper",
        start_url: str,
        html: str
    ) -> set[str]:
        """Extract all internal documentation links from HTML navigation."""
        urls = set()
        parsed_start = urlparse(start_url)
        base_domain = parsed_start.netloc
        base_path = parsed_start.path.rstrip('/') or ''

        soup = BeautifulSoup(html, 'html.parser')

        # Find all links
        for a in soup.find_all('a', href=True):
            href = a['href']

            # Skip external, anchors, javascript
            if href.startswith(('#', 'javascript:', 'mailto:', 'tel:')):
                continue

            # Resolve relative URLs
            if href.startswith('/'):
                full_url = f"{parsed_start.scheme}://{base_domain}{href}"
            elif href.startswith('http'):
                full_url = href
            elif not href.startswith(('http', '//')):
                # Relative path
                full_url = f"{parsed_start.scheme}://{base_domain}{base_path}/{href}"
            else:
                continue

            # Parse and validate
            parsed = urlparse(full_url)

            # Must be same domain or subdomain
            if not (parsed.netloc == base_domain or parsed.netloc.endswith('.' + base_domain)):
                continue

            # Clean URL (remove fragments, normalize)
            clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
            if not clean_url:
                continue

            # Skip non-doc URLs
            skip_patterns = [
                '/api/', '/assets/', '/images/', '/_next/', '/static/',
                '.png', '.jpg', '.svg', '.pdf', '.css', '.js',
                'github.com', 'twitter.com', 'discord.', 'telegram.'
            ]
            if any(p in clean_url.lower() for p in skip_patterns):
                continue

            urls.add(clean_url)

        # Also try to discover more pages by following first-level nav links
        # This helps with deeply nested docs
        first_level = list(urls)[:20]  # Limit to avoid too many requests
        for url in first_level:
            try:
                sub_html, status = await stealth.fetch(url, timeout=10)
                if status == 200 and sub_html:
                    sub_soup = BeautifulSoup(sub_html, 'html.parser')
                    for a in sub_soup.find_all('a', href=True):
                        href = a['href']
                        if href.startswith('/'):
                            full_url = f"{parsed_start.scheme}://{base_domain}{href}"
                            parsed = urlparse(full_url)
                            clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
                            if parsed.netloc == base_domain and not any(p in clean_url.lower() for p in skip_patterns):
                                urls.add(clean_url)
            except Exception:
                continue

        return urls

    async def _crawl_with_http(
        self,
        start_url: str,
        project: str,
        expected_urls: set[str]
    ):
        """Crawl using stealth HTTP client (TLS fingerprint bypass) with parallel requests."""
        urls_to_scrape = [url for url in expected_urls if url not in self.visited] if expected_urls else [start_url]

        # Limit to max_pages if set (0 = no limit)
        if self.max_pages > 0 and len(urls_to_scrape) > self.max_pages:
            urls_to_scrape = urls_to_scrape[:self.max_pages]

        total_urls = len(urls_to_scrape)
        logger.info(f"Starting parallel scrape of {total_urls} URLs (concurrency: 15)")

        # Semaphore to limit concurrent requests
        semaphore = asyncio.Semaphore(15)
        results_lock = asyncio.Lock()
        scraped_count = [0]  # Use list to allow modification in nested function

        async def scrape_single(stealth: "StealthHTTPScraper", url: str) -> ScrapedPage | None:
            """Scrape a single URL with rate limiting."""
            async with semaphore:
                if url in self.visited:
                    return None

                self.visited.add(url)

                try:
                    # Fetch with Chrome TLS fingerprint
                    html, status = await stealth.fetch(url)

                    # Check if blocked
                    if stealth.needs_browser(html, status):
                        self.failed.add(url)
                        return None

                    if status != 200 or not html:
                        self.failed.add(url)
                        return None

                    # Parse
                    soup = BeautifulSoup(html, 'html.parser')

                    # Detect platform on first successful page
                    async with results_lock:
                        if len(self.pages) == 0 and not self.platform:
                            self.platform, self.platform_config, _ = detect_platform(html, url)

                    # Extract content
                    text, title = extract_content(soup, self.platform_config or {})

                    if text and len(text) > 100:
                        page = ScrapedPage(
                            url=url,
                            title=title,
                            text=text,
                            project=project,
                            platform=self.platform,
                        )
                        async with results_lock:
                            scraped_count[0] += 1
                            if scraped_count[0] % 25 == 0 or scraped_count[0] == total_urls:
                                logger.info(f"Progress: {scraped_count[0]}/{total_urls} pages scraped")
                        return page

                    return None

                except Exception as e:
                    logger.debug(f"Error scraping {url}: {e}")
                    self.failed.add(url)
                    return None

                finally:
                    # Small delay to be polite (but concurrent so overall fast)
                    await asyncio.sleep(random.uniform(0.1, 0.3))

        # Process in batches for memory efficiency
        batch_size = 100
        async with StealthHTTPScraper() as stealth:
            for batch_start in range(0, len(urls_to_scrape), batch_size):
                batch = urls_to_scrape[batch_start:batch_start + batch_size]

                # Scrape batch in parallel
                tasks = [scrape_single(stealth, url) for url in batch]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                # Collect successful pages
                for result in results:
                    if isinstance(result, ScrapedPage):
                        self.pages.append(result)

                logger.info(f"Batch {batch_start//batch_size + 1}/{(len(urls_to_scrape)-1)//batch_size + 1} complete: "
                           f"{len(self.pages)} total pages scraped")

    async def _crawl_with_playwright(
        self,
        start_url: str,
        project: str,
        expected_urls: set[str]
    ):
        """Crawl using Playwright browser - single session for all pages."""
        queue = list(expected_urls) if expected_urls else [start_url]
        retry_count = {}  # Track retries per URL

        async with PlaywrightScraper() as browser:
            # First, load the start page and extract all nav links
            logger.info("Loading initial page to extract navigation...")
            html, status = await browser.fetch(start_url, wait_time=3.0)

            if html and len(html) > 1000:
                # Detect platform
                self.platform, self.platform_config, _ = detect_platform(html, start_url)

                # Extract nav links directly from browser (works with JS-rendered navs)
                nav_links = await browser.extract_nav_links(start_url)

                # Add nav links to queue
                for link in nav_links:
                    if link not in self.visited and link not in queue:
                        queue.append(link)

                logger.info(f"Found {len(nav_links)} navigation links, queue size: {len(queue)}")

                # Process first page
                soup = BeautifulSoup(html, 'html.parser')
                text, title = extract_content(soup, self.platform_config)
                if text and len(text) > 100:
                    self.pages.append(ScrapedPage(
                        url=browser.page.url,  # Use actual URL after redirect
                        title=title,
                        text=text,
                        project=project,
                        platform=self.platform,
                    ))
                    self.visited.add(browser.page.url)
                    self.visited.add(start_url)
                    limit_str = str(self.max_pages) if self.max_pages > 0 else "∞"
                    logger.info(f"[{len(self.pages)}/{limit_str}] Scraped: {browser.page.url[:80]}")

            # Now crawl the rest
            consecutive_failures = 0
            max_consecutive_failures = 5

            while queue and (self.max_pages == 0 or len(self.pages) < self.max_pages):
                url = queue.pop(0)

                if url in self.visited:
                    continue

                # Check retry count
                if url in retry_count and retry_count[url] >= 2:
                    self.failed.add(url)
                    continue

                self.visited.add(url)

                # Fetch with browser
                html, status = await browser.fetch(url, wait_time=2.0)

                if not html or len(html) < 500:
                    retry_count[url] = retry_count.get(url, 0) + 1
                    if retry_count[url] < 2:
                        queue.append(url)  # Re-queue for retry
                    else:
                        self.failed.add(url)
                    consecutive_failures += 1

                    # If too many failures, something is wrong
                    if consecutive_failures >= max_consecutive_failures:
                        logger.warning(f"Too many consecutive failures ({consecutive_failures}), checking browser health...")
                        # Try to reload start page to reset session
                        await browser.fetch(start_url, wait_time=3.0)
                        consecutive_failures = 0
                    continue

                consecutive_failures = 0

                # Parse
                soup = BeautifulSoup(html, 'html.parser')

                # Extract content
                text, title = extract_content(soup, self.platform_config)

                if text and len(text) > 100:
                    actual_url = browser.page.url  # URL after any redirects
                    self.pages.append(ScrapedPage(
                        url=actual_url,
                        title=title,
                        text=text,
                        project=project,
                        platform=self.platform,
                    ))
                    limit_str = str(self.max_pages) if self.max_pages > 0 else "∞"
                    logger.info(f"[{len(self.pages)}/{limit_str}] Scraped: {actual_url[:80]}")

                    # Extract more links from this page
                    if len(queue) < 50:
                        page_links = await browser.extract_nav_links(actual_url)
                        for link in page_links:
                            if link not in self.visited and link not in queue:
                                queue.append(link)

                # Delay between pages
                await asyncio.sleep(random.uniform(0.5, 1.5))

    async def _retry_with_playwright(self, urls: list[str], project: str):
        """Retry failed URLs with Playwright."""
        async with PlaywrightScraper() as browser:
            for url in urls:
                if self.max_pages > 0 and len(self.pages) >= self.max_pages:
                    break

                html, status = await browser.fetch(url, wait_time=3.0)

                if not html or len(html) < 500:
                    self.failed.add(url)
                    continue

                soup = BeautifulSoup(html, 'html.parser')
                text, title = extract_content(soup, self.platform_config)

                if text and len(text) > 100:
                    self.pages.append(ScrapedPage(
                        url=url,
                        title=title,
                        text=text,
                        project=project,
                        platform=self.platform,
                    ))
                    logger.info(f"[RETRY OK] {url[:80]}")
                else:
                    self.failed.add(url)

                await asyncio.sleep(random.uniform(1.5, 3.0))


# ============================================================================
# Chunking
# ============================================================================

@dataclass
class DocChunk:
    text: str
    url: str
    project: str
    title: str
    chunk_index: int
    platform: str


class SmartChunker:
    """Chunk documents with semantic awareness."""

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size * 4  # chars (approx 4 chars per token)
        self.overlap = overlap * 4

    def chunk_pages(self, pages: list[ScrapedPage]) -> list[DocChunk]:
        """Chunk all pages."""
        all_chunks = []
        for page in pages:
            chunks = self._chunk_text(page)
            all_chunks.extend(chunks)
        return all_chunks

    def _chunk_text(self, page: ScrapedPage) -> list[DocChunk]:
        """Chunk a single page."""
        text = page.text

        if len(text) <= self.chunk_size:
            return [DocChunk(
                text=text,
                url=page.url,
                project=page.project,
                title=page.title,
                chunk_index=0,
                platform=page.platform,
            )]

        chunks = []
        start = 0
        chunk_idx = 0

        while start < len(text):
            end = start + self.chunk_size

            # Find best break point
            if end < len(text):
                # Paragraph break
                para_break = text.rfind('\n\n', start, end)
                if para_break > start + self.chunk_size // 2:
                    end = para_break
                else:
                    # Sentence break
                    for sep in ['. ', '? ', '! ', '\n']:
                        sent_break = text.rfind(sep, start + self.chunk_size // 2, end)
                        if sent_break > 0:
                            end = sent_break + len(sep)
                            break

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(DocChunk(
                    text=chunk_text,
                    url=page.url,
                    project=page.project,
                    title=page.title,
                    chunk_index=chunk_idx,
                    platform=page.platform,
                ))
                chunk_idx += 1

            start = max(start + 1, end - self.overlap)

        return chunks


# ============================================================================
# Indexer (Qdrant)
# ============================================================================

class DocIndexer:
    """Index document chunks in Qdrant."""

    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "smm_project_docs",
        embedding_model: str = "BAAI/bge-large-en-v1.5",
    ):
        from sentence_transformers import SentenceTransformer
        from qdrant_client import QdrantClient
        from qdrant_client.models import VectorParams, Distance

        self.collection_name = collection_name
        self.qdrant = QdrantClient(url=qdrant_url)

        logger.info(f"Loading embedding model: {embedding_model}")
        self.model = SentenceTransformer(embedding_model)
        self.vector_size = self.model.get_sentence_embedding_dimension()

        self._ensure_collection()

    def _ensure_collection(self):
        """Create collection if not exists."""
        from qdrant_client.models import VectorParams, Distance

        collections = [c.name for c in self.qdrant.get_collections().collections]
        if self.collection_name not in collections:
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE)
            )
            logger.info(f"Created collection: {self.collection_name}")

    def _generate_id(self, chunk: DocChunk) -> str:
        """Generate unique ID for chunk."""
        content = f"{chunk.project}:{chunk.url}:{chunk.chunk_index}"
        return hashlib.md5(content.encode()).hexdigest()

    def index_chunks(self, chunks: list[DocChunk], batch_size: int = 32):
        """Embed and index chunks."""
        from qdrant_client.models import PointStruct

        logger.info(f"Indexing {len(chunks)} chunks...")

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]

            # Embed
            texts = [c.text for c in batch]
            embeddings = self.model.encode(texts, normalize_embeddings=True)

            # Create points
            points = []
            for chunk, embedding in zip(batch, embeddings):
                points.append(PointStruct(
                    id=self._generate_id(chunk),
                    vector=embedding.tolist(),
                    payload={
                        "text": chunk.text,
                        "url": chunk.url,
                        "project": chunk.project,
                        "title": chunk.title,
                        "chunk_index": chunk.chunk_index,
                        "platform": chunk.platform,
                    }
                ))

            self.qdrant.upsert(collection_name=self.collection_name, points=points)
            logger.info(f"Indexed batch {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1}")

        logger.info(f"Done indexing {len(chunks)} chunks")

    def search(self, query: str, project: Optional[str] = None, limit: int = 5) -> list[dict]:
        """Search for relevant chunks."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        # BGE instruction prefix for asymmetric retrieval (improves ~5-10%)
        query_with_prefix = f"Represent this sentence for searching relevant passages: {query}"
        query_vec = self.model.encode(query_with_prefix, normalize_embeddings=True)

        filter_conditions = None
        if project:
            filter_conditions = Filter(
                must=[FieldCondition(key="project", match=MatchValue(value=project))]
            )

        results = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vec.tolist(),
            query_filter=filter_conditions,
            limit=limit
        )

        return [
            {
                "text": r.payload["text"],
                "url": r.payload["url"],
                "project": r.payload["project"],
                "title": r.payload["title"],
                "score": r.score
            }
            for r in results.points
        ]

    def delete_project(self, project: str):
        """Delete all chunks for a project."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        self.qdrant.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="project", match=MatchValue(value=project))]
            )
        )
        logger.info(f"Deleted all chunks for project: {project}")


# ============================================================================
# Main Pipeline
# ============================================================================

async def scrape_and_index(
    docs_url: str,
    project: str,
    collection_name: str = "smm_project_docs",
    max_pages: int = 0,  # 0 = unlimited, full coverage
) -> dict:
    """
    Complete pipeline: scrape docs, chunk, embed, index.

    Args:
        docs_url: Documentation site URL
        project: Project name
        collection_name: Qdrant collection name
        max_pages: Maximum pages to scrape

    Returns:
        dict with stats
    """
    # Scrape
    scraper = RobustDocScraper(max_pages=max_pages)
    result = await scraper.scrape(docs_url, project)

    if not result.pages:
        logger.error("No pages scraped!")
        return {
            "success": False,
            "error": "No pages scraped",
            "failed_urls": result.failed_urls,
        }

    # Chunk
    chunker = SmartChunker()
    chunks = chunker.chunk_pages(result.pages)
    logger.info(f"Created {len(chunks)} chunks from {len(result.pages)} pages")

    # Index
    indexer = DocIndexer(collection_name=collection_name)
    indexer.index_chunks(chunks)

    return {
        "success": True,
        "project": project,
        "platform": result.platform,
        "pages_scraped": result.total_scraped,
        "pages_failed": result.total_failed,
        "coverage_percent": result.coverage_percent,
        "chunks_indexed": len(chunks),
        "duration_seconds": result.duration_seconds,
        "failed_urls": result.failed_urls[:10],  # First 10
    }


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python robust_scraper.py <docs_url> <project_name> [max_pages]")
        print("Example: python robust_scraper.py https://docs.aave.com aave 100")
        sys.exit(1)

    docs_url = sys.argv[1]
    project = sys.argv[2]
    max_pages = int(sys.argv[3]) if len(sys.argv) > 3 else 0  # 0 = unlimited

    limit_str = f"max {max_pages}" if max_pages > 0 else "unlimited"
    print(f"Scraping {project} from {docs_url} ({limit_str} pages)...")

    result = asyncio.run(scrape_and_index(docs_url, project, max_pages=max_pages))

    print("\n" + "="*60)
    print(json.dumps(result, indent=2))
