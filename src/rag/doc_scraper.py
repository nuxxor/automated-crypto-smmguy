"""
Project Documentation Scraper + RAG Indexer
Scrapes docs sites, chunks content, embeds with BGE, indexes in Qdrant
"""

import asyncio
import hashlib
import re
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse
from typing import Optional
import httpx
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Config
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "smm_project_docs"
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
CHUNK_SIZE = 500  # tokens approx (chars / 4)
CHUNK_OVERLAP = 50


@dataclass
class DocChunk:
    text: str
    url: str
    project: str
    title: str
    chunk_index: int


class DocScraper:
    """Scrape documentation sites and extract text content."""

    def __init__(self):
        self.client = httpx.AsyncClient(
            follow_redirects=True,
            timeout=30.0,
            headers={"User-Agent": "Mozilla/5.0 (compatible; DocBot/1.0)"}
        )
        self.visited: set[str] = set()

    async def close(self):
        await self.client.aclose()

    def _normalize_url(self, url: str, base_url: str) -> Optional[str]:
        """Normalize URL and filter out non-doc links."""
        if not url:
            return None

        # Make absolute
        full_url = urljoin(base_url, url)
        parsed = urlparse(full_url)

        # Remove fragments and query params
        clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"

        # Filter out non-doc URLs
        skip_patterns = [
            '/api/', '/assets/', '/images/', '.png', '.jpg', '.svg', '.pdf',
            '/twitter', '/discord', '/github', 'mailto:', 'javascript:'
        ]
        if any(p in clean_url.lower() for p in skip_patterns):
            return None

        return clean_url

    def _extract_text(self, soup: BeautifulSoup) -> tuple[str, str]:
        """Extract main text content and title from page."""
        # Remove script, style, nav elements
        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
            tag.decompose()

        # Get title
        title = ""
        if soup.title:
            title = soup.title.string or ""
        elif soup.find('h1'):
            title = soup.find('h1').get_text(strip=True)

        # Try to find main content area
        main_content = (
            soup.find('main') or
            soup.find('article') or
            soup.find(class_=re.compile(r'content|docs|markdown', re.I)) or
            soup.find('div', class_=re.compile(r'prose', re.I)) or
            soup.body
        )

        if not main_content:
            return "", title

        # Get text with some structure preservation
        text = main_content.get_text(separator='\n', strip=True)

        # Clean up excessive whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)

        return text.strip(), title.strip()

    async def scrape_page(self, url: str) -> tuple[str, str, list[str]]:
        """Scrape a single page. Returns (text, title, links)."""
        try:
            resp = await self.client.get(url)
            resp.raise_for_status()

            soup = BeautifulSoup(resp.text, 'html.parser')
            text, title = self._extract_text(soup)

            # Find links to other doc pages
            links = []
            for a in soup.find_all('a', href=True):
                normalized = self._normalize_url(a['href'], url)
                if normalized and normalized not in self.visited:
                    links.append(normalized)

            return text, title, links

        except Exception as e:
            logger.warning(f"Failed to scrape {url}: {e}")
            return "", "", []

    async def crawl_docs(self, start_url: str, project: str, max_pages: int = 100) -> list[dict]:
        """Crawl documentation site starting from start_url."""
        pages = []
        queue = [start_url]
        base_domain = urlparse(start_url).netloc

        while queue and len(pages) < max_pages:
            url = queue.pop(0)

            if url in self.visited:
                continue

            # Stay on same domain
            if urlparse(url).netloc != base_domain:
                continue

            self.visited.add(url)
            logger.info(f"[{len(pages)+1}/{max_pages}] Scraping: {url}")

            text, title, links = await self.scrape_page(url)

            if text and len(text) > 100:  # Skip empty/tiny pages
                pages.append({
                    "url": url,
                    "title": title,
                    "text": text,
                    "project": project
                })

            # Add new links to queue
            for link in links:
                if link not in self.visited and link not in queue:
                    queue.append(link)

            # Small delay to be polite
            await asyncio.sleep(0.5)

        logger.info(f"Crawled {len(pages)} pages from {project}")
        return pages


class TextChunker:
    """Split text into overlapping chunks."""

    def __init__(self, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
        self.chunk_size = chunk_size * 4  # Approx chars
        self.overlap = overlap * 4

    def chunk_text(self, text: str, url: str, project: str, title: str) -> list[DocChunk]:
        """Split text into chunks with overlap."""
        if len(text) <= self.chunk_size:
            return [DocChunk(text=text, url=url, project=project, title=title, chunk_index=0)]

        chunks = []
        start = 0
        chunk_idx = 0

        while start < len(text):
            end = start + self.chunk_size

            # Try to break at paragraph or sentence
            if end < len(text):
                # Look for paragraph break
                para_break = text.rfind('\n\n', start, end)
                if para_break > start + self.chunk_size // 2:
                    end = para_break
                else:
                    # Look for sentence break
                    sent_break = max(
                        text.rfind('. ', start, end),
                        text.rfind('? ', start, end),
                        text.rfind('! ', start, end)
                    )
                    if sent_break > start + self.chunk_size // 2:
                        end = sent_break + 1

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(DocChunk(
                    text=chunk_text,
                    url=url,
                    project=project,
                    title=title,
                    chunk_index=chunk_idx
                ))
                chunk_idx += 1

            start = end - self.overlap

        return chunks


class DocIndexer:
    """Embed and index document chunks in Qdrant."""

    def __init__(self):
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.qdrant = QdrantClient(url=QDRANT_URL)
        self._ensure_collection()

    def _ensure_collection(self):
        """Create collection if not exists."""
        collections = [c.name for c in self.qdrant.get_collections().collections]
        if COLLECTION_NAME not in collections:
            self.qdrant.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=1024, distance=Distance.COSINE)
            )
            logger.info(f"Created collection: {COLLECTION_NAME}")

    def _generate_id(self, chunk: DocChunk) -> str:
        """Generate unique ID for chunk."""
        content = f"{chunk.project}:{chunk.url}:{chunk.chunk_index}"
        return hashlib.md5(content.encode()).hexdigest()

    def index_chunks(self, chunks: list[DocChunk], batch_size: int = 32):
        """Embed and index chunks."""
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
                        "chunk_index": chunk.chunk_index
                    }
                ))

            # Upsert
            self.qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
            logger.info(f"Indexed batch {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1}")

        logger.info(f"Done indexing {len(chunks)} chunks")

    def search(self, query: str, project: Optional[str] = None, limit: int = 5) -> list[dict]:
        """Search for relevant chunks."""
        query_vec = self.model.encode(query, normalize_embeddings=True)

        filter_conditions = None
        if project:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            filter_conditions = Filter(
                must=[FieldCondition(key="project", match=MatchValue(value=project))]
            )

        results = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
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


async def scrape_and_index(docs_url: str, project: str, max_pages: int = 50):
    """Main function: scrape docs site and index in Qdrant."""

    # Scrape
    scraper = DocScraper()
    try:
        pages = await scraper.crawl_docs(docs_url, project, max_pages)
    finally:
        await scraper.close()

    if not pages:
        logger.error("No pages scraped!")
        return

    # Chunk
    chunker = TextChunker()
    all_chunks = []
    for page in pages:
        chunks = chunker.chunk_text(
            text=page["text"],
            url=page["url"],
            project=page["project"],
            title=page["title"]
        )
        all_chunks.extend(chunks)

    logger.info(f"Created {len(all_chunks)} chunks from {len(pages)} pages")

    # Index
    indexer = DocIndexer()
    indexer.index_chunks(all_chunks)

    return len(pages), len(all_chunks)


# CLI
if __name__ == "__main__":
    import sys

    DOCS_SITES = {
        "aave": "https://aave.com/docs",
        "eigenlayer": "https://docs.eigenlayer.xyz/",
        "uniswap": "https://docs.uniswap.org/",
        "arbitrum": "https://docs.arbitrum.io/",
    }

    if len(sys.argv) < 2:
        print("Usage: python doc_scraper.py <project> [max_pages]")
        print(f"Available: {', '.join(DOCS_SITES.keys())}")
        sys.exit(1)

    project = sys.argv[1].lower()
    max_pages = int(sys.argv[2]) if len(sys.argv) > 2 else 50

    if project not in DOCS_SITES:
        print(f"Unknown project: {project}")
        print(f"Available: {', '.join(DOCS_SITES.keys())}")
        sys.exit(1)

    docs_url = DOCS_SITES[project]
    print(f"Scraping {project} docs from {docs_url} (max {max_pages} pages)...")

    pages, chunks = asyncio.run(scrape_and_index(docs_url, project, max_pages))
    print(f"\nDone! Scraped {pages} pages, indexed {chunks} chunks")
