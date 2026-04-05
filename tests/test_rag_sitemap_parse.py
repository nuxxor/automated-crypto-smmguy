from src.rag.robust_scraper import parse_sitemap_xml


def test_parse_sitemap_urlset_with_namespace_filters_assets() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://docs.example.com/intro</loc></url>
      <url><loc>https://docs.example.com/assets/logo.png</loc></url>
    </urlset>
    """

    urls = parse_sitemap_xml(xml, base_url="https://docs.example.com")
    assert "https://docs.example.com/intro" in urls
    assert all("logo.png" not in u for u in urls)


def test_parse_sitemap_index_returns_child_sitemaps() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <sitemap><loc>https://docs.example.com/sitemap-1.xml</loc></sitemap>
      <sitemap><loc>https://docs.example.com/sitemap-2.xml</loc></sitemap>
    </sitemapindex>
    """

    urls = parse_sitemap_xml(xml, base_url="https://docs.example.com")
    assert "https://docs.example.com/sitemap-1.xml" in urls
    assert "https://docs.example.com/sitemap-2.xml" in urls

