#!/usr/bin/env python3
"""
End-to-end test: Brave Search -> Web Scraper -> RAG-ready chunks

Tests the complete documentation discovery pipeline:
1. Find docs URLs via Brave Search
2. Scrape documentation pages
3. Chunk content for RAG

Usage:
    python scripts/test_docs_discovery.py eigenlayer
    python scripts/test_docs_discovery.py uniswap --max-pages 10
"""

import asyncio
import argparse
import json
import logging
import sys
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.brave_search import BraveSearchClient

try:
    # Preferred implementation (single source of truth for docs scraping)
    from src.rag.robust_scraper import RobustDocScraper, SmartChunker
    HAS_ROBUST_RAG = True
except Exception:
    HAS_ROBUST_RAG = False
    from src.data.web_scraper import WebScraper

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Output directory
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "docs_scraped"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class ScrapedDocument:
    """Minimal scraped doc container for this script."""
    url: str
    title: str
    content: str
    chunks: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


async def discover_and_scrape(
    project_name: str,
    max_pages: int = 20,
    save_output: bool = True,
) -> list[ScrapedDocument]:
    """
    Complete pipeline: discover docs via Brave, scrape pages, return RAG-ready chunks.

    Args:
        project_name: Name of the project to research
        max_pages: Maximum pages to scrape
        save_output: Whether to save results to JSON

    Returns:
        List of scraped documents with chunks
    """
    print(f"\n{'='*60}")
    print(f"Documentation Discovery: {project_name}")
    print(f"{'='*60}")

    all_docs: list[ScrapedDocument] = []

    # Step 1: Find docs sites via Brave Search
    print(f"\n[Step 1] Searching for {project_name} documentation...")

    try:
        async with BraveSearchClient() as brave:
            docs_sites = await brave.find_docs_sites(project_name)
            print(f"  Found {len(docs_sites)} documentation sites:")
            for site in docs_sites[:5]:
                print(f"    - {site}")
    except Exception as e:
        logger.warning(f"Brave search failed: {e}")
        docs_sites = []

    if not docs_sites:
        print("  No docs sites found via search. Using common patterns...")
        docs_sites = [
            f"https://docs.{project_name.lower()}.xyz",
            f"https://docs.{project_name.lower()}.org",
            f"https://docs.{project_name.lower()}.io",
        ]

    # Step 2: Scrape each docs site
    print(f"\n[Step 2] Scraping documentation sites...")

    for site in docs_sites[:3]:  # Limit to top 3 sites
        print(f"\n  Processing: {site}")

        if HAS_ROBUST_RAG:
            # Robust pipeline (sitemap-first, stealth HTTP, Playwright fallback)
            scraper = RobustDocScraper(max_pages=max_pages)
            result = await scraper.scrape(site, project=project_name.lower())
            if not result.pages:
                print(f"    Failed to scrape any pages (platform={result.platform})")
                continue

            chunker = SmartChunker(chunk_size=250, overlap=50)  # ~1k chars chunks

            for page in result.pages:
                chunks = chunker.chunk_pages([page])
                all_docs.append(
                    ScrapedDocument(
                        url=page.url,
                        title=page.title,
                        content=page.text,
                        chunks=[c.text for c in chunks],
                        metadata={"platform": page.platform, "scraped_at": page.scraped_at},
                    )
                )

            total_chunks = sum(len(d.chunks) for d in all_docs)
            print(
                f"    Scraped {len(result.pages)} pages (coverage {result.coverage_percent}%), "
                f"{total_chunks} chunks"
            )
        else:
            # Fallback pipeline (httpx/Playwright); kept for environments without rag extras.
            async with WebScraper(chunk_size=800, chunk_overlap=100, timeout=60) as scraper:
                # Try sitemap first
                urls = await scraper.discover_urls_from_sitemap(site)
                if urls:
                    print(f"    Found {len(urls)} URLs from sitemap")
                else:
                    # Fall back to crawling
                    print(f"    No sitemap, crawling links...")
                    urls = await scraper._discover_urls_by_crawling(site, max_depth=2)
                    print(f"    Discovered {len(urls)} URLs")

                # Limit pages
                urls = list(urls)[:max_pages]

                # Scrape pages
                if urls:
                    docs = await scraper.scrape_multiple(urls, max_concurrent=2)
                    for d in docs:
                        all_docs.append(
                            ScrapedDocument(
                                url=d.url,
                                title=d.title,
                                content=d.content,
                                chunks=d.chunks,
                                metadata=d.metadata,
                            )
                        )

                    total_chunks = sum(len(d.chunks) for d in all_docs)
                    print(f"    Scraped {len(docs)} pages, {total_chunks} chunks")

    # Step 3: Summary and save
    print(f"\n[Step 3] Results Summary")
    print(f"  Total pages scraped: {len(all_docs)}")
    total_chunks = sum(len(d.chunks) for d in all_docs)
    total_chars = sum(len(d.content) for d in all_docs)
    print(f"  Total chunks: {total_chunks}")
    print(f"  Total content: {total_chars:,} characters")

    if save_output and all_docs:
        # Save to JSON
        output_file = OUTPUT_DIR / f"{project_name.lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        output_data = {
            "project": project_name,
            "scraped_at": datetime.now().isoformat(),
            "stats": {
                "pages": len(all_docs),
                "chunks": total_chunks,
                "characters": total_chars,
            },
            "documents": [
                {
                    "url": doc.url,
                    "title": doc.title,
                    "content_length": len(doc.content),
                    "chunks": doc.chunks,
                    "metadata": doc.metadata,
                }
                for doc in all_docs
            ],
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print(f"\n  Output saved to: {output_file}")

    return all_docs


async def main():
    parser = argparse.ArgumentParser(description="Discover and scrape project documentation")
    parser.add_argument("project", help="Project name to research (e.g., eigenlayer, uniswap)")
    parser.add_argument("--max-pages", type=int, default=20, help="Max pages to scrape per site")
    parser.add_argument("--no-save", action="store_true", help="Don't save output to file")

    args = parser.parse_args()

    docs = await discover_and_scrape(
        project_name=args.project,
        max_pages=args.max_pages,
        save_output=not args.no_save,
    )

    if docs:
        print(f"\n[Sample Chunks]")
        for doc in docs[:2]:
            if doc.chunks:
                print(f"\n  From: {doc.title[:50]}")
                print(f"  ---")
                print(f"  {doc.chunks[0][:300]}...")
                print(f"  ---")


if __name__ == "__main__":
    asyncio.run(main())
