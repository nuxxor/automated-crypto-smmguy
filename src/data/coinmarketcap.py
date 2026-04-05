"""
CoinMarketCap API Client

FREE tier (10K calls/month) for:
- Token prices & market data
- Market cap, volume, rankings
- Contract address lookup
- Token metadata

API Docs: https://coinmarketcap.com/api/documentation/v1/
"""

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx

from src.config import get_settings

logger = logging.getLogger(__name__)

CMC_API_URL = "https://pro-api.coinmarketcap.com/v1"
CMC_API_URL_V2 = "https://pro-api.coinmarketcap.com/v2"


@dataclass
class TokenData:
    """Token data from CoinMarketCap."""
    id: int
    name: str
    symbol: str
    slug: str

    # Price data
    price_usd: float | None = None
    price_change_1h: float | None = None
    price_change_24h: float | None = None
    price_change_7d: float | None = None

    # Market data
    market_cap: float | None = None
    volume_24h: float | None = None
    circulating_supply: float | None = None
    total_supply: float | None = None
    max_supply: float | None = None

    # Metadata
    rank: int | None = None
    platform: str | None = None  # e.g., "Ethereum"
    contract_address: str | None = None
    logo: str | None = None
    website: str | None = None
    twitter: str | None = None
    description: str | None = None
    tags: list[str] = field(default_factory=list)

    # Timestamps
    date_added: datetime | None = None
    last_updated: datetime | None = None

    def format_price(self) -> str:
        """Format price for display."""
        if self.price_usd is None:
            return "N/A"
        if self.price_usd >= 1:
            return f"${self.price_usd:,.2f}"
        return f"${self.price_usd:.6f}"

    def format_market_cap(self) -> str:
        """Format market cap for display."""
        if self.market_cap is None:
            return "N/A"
        if self.market_cap >= 1_000_000_000:
            return f"${self.market_cap / 1_000_000_000:.2f}B"
        if self.market_cap >= 1_000_000:
            return f"${self.market_cap / 1_000_000:.2f}M"
        return f"${self.market_cap:,.0f}"

    def format_change_24h(self) -> str:
        """Format 24h change for display."""
        if self.price_change_24h is None:
            return "N/A"
        sign = "+" if self.price_change_24h >= 0 else ""
        return f"{sign}{self.price_change_24h:.2f}%"


class CoinMarketCapClient:
    """
    CoinMarketCap API client for token data.

    FREE tier: 10,000 calls/month

    Usage:
        async with CoinMarketCapClient() as client:
            # Get token by symbol
            eth = await client.get_token("ETH")
            print(f"ETH: {eth.format_price()}")

            # Search by contract address
            token = await client.get_by_contract("ethereum", "0x...")

            # Get top tokens
            top = await client.get_top_tokens(limit=10)
    """

    # Token rebrand mappings
    SYMBOL_ALIASES = {
        "MATIC": "POL",  # Polygon rebranded to POL in 2024
        "RNDR": "RENDER",  # Render rebranded
    }

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 30.0,
    ):
        settings = get_settings()
        self.api_key = api_key or settings.cmc_api_key
        if not self.api_key:
            raise ValueError("CMC_API_KEY not set in environment")

        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self._last_request: float = 0

    async def __aenter__(self) -> "CoinMarketCapClient":
        self._client = httpx.AsyncClient(
            timeout=self.timeout,
            headers={
                "Accept": "application/json",
                "X-CMC_PRO_API_KEY": self.api_key,
            },
        )
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client:
            await self._client.aclose()

    async def _rate_limit_wait(self) -> None:
        """Respect CMC rate limit (30 req/min on free plan = 2 sec between)."""
        import time
        now = time.time()
        elapsed = now - self._last_request
        if elapsed < 2.1:  # 2.1 sec to be safe
            await asyncio.sleep(2.1 - elapsed)
        self._last_request = time.time()

    async def _get(self, url: str, params: dict | None = None) -> dict:
        """Make GET request."""
        if not self._client:
            raise RuntimeError("Client not initialized. Use async with.")

        await self._rate_limit_wait()
        response = await self._client.get(url, params=params)

        # Check for CMC-specific errors
        data = response.json()
        status = data.get("status", {})

        if status.get("error_code"):
            error_msg = status.get("error_message", "Unknown CMC error")
            logger.error(f"CMC API error: {error_msg}")
            raise ValueError(error_msg)

        response.raise_for_status()
        return data

    # =========================================================================
    # Token Lookup
    # =========================================================================

    async def get_token(self, symbol: str) -> TokenData | None:
        """
        Get token data by symbol.

        Args:
            symbol: Token symbol (e.g., "ETH", "BTC", "AAVE")

        Returns:
            TokenData or None if not found
        """
        try:
            # Handle rebranded tokens
            symbol_upper = symbol.upper()
            if symbol_upper in self.SYMBOL_ALIASES:
                symbol_upper = self.SYMBOL_ALIASES[symbol_upper]

            # Get quotes (price data)
            data = await self._get(
                f"{CMC_API_URL}/cryptocurrency/quotes/latest",
                params={"symbol": symbol_upper, "convert": "USD"},
            )

            tokens = data.get("data", {})
            if not tokens:
                return None

            # CMC returns dict keyed by symbol
            token_list = tokens.get(symbol_upper, [])
            if not token_list:
                return None

            # Take first match (most popular)
            token = token_list[0] if isinstance(token_list, list) else token_list

            return self._parse_token(token)

        except Exception as e:
            logger.error(f"Error fetching token {symbol}: {e}")
            return None

    async def get_token_by_id(self, cmc_id: int) -> TokenData | None:
        """Get token by CMC ID."""
        try:
            data = await self._get(
                f"{CMC_API_URL}/cryptocurrency/quotes/latest",
                params={"id": str(cmc_id), "convert": "USD"},
            )

            tokens = data.get("data", {})
            token = tokens.get(str(cmc_id))
            if not token:
                return None

            return self._parse_token(token)

        except Exception as e:
            logger.error(f"Error fetching token by ID {cmc_id}: {e}")
            return None

    async def get_token_by_slug(self, slug: str) -> TokenData | None:
        """Get token by slug (e.g., 'ethereum', 'bitcoin')."""
        try:
            data = await self._get(
                f"{CMC_API_URL}/cryptocurrency/quotes/latest",
                params={"slug": slug.lower(), "convert": "USD"},
            )

            tokens = data.get("data", {})
            if not tokens:
                return None

            # Get first token from dict
            token = next(iter(tokens.values()), None)
            if not token:
                return None

            return self._parse_token(token)

        except Exception as e:
            logger.error(f"Error fetching token by slug {slug}: {e}")
            return None

    # =========================================================================
    # Contract Address Lookup
    # =========================================================================

    async def get_by_contract(
        self,
        platform: str,
        contract_address: str,
    ) -> TokenData | None:
        """
        Get token by contract address.

        Args:
            platform: Platform slug (e.g., "ethereum", "bsc", "solana")
            contract_address: Token contract address

        Returns:
            TokenData or None if not found
        """
        try:
            # V2 endpoint supports contract address lookup
            data = await self._get(
                f"{CMC_API_URL_V2}/cryptocurrency/info",
                params={"address": contract_address},
            )

            tokens = data.get("data", {})
            if not tokens:
                return None

            # Get first match
            token_info = next(iter(tokens.values()), None)
            if not token_info:
                return None

            # Get full data with prices
            cmc_id = token_info.get("id")
            if cmc_id:
                return await self.get_token_by_id(cmc_id)

            return self._parse_token_info(token_info)

        except Exception as e:
            logger.error(f"Error fetching by contract {contract_address}: {e}")
            return None

    # =========================================================================
    # Search & Discovery
    # =========================================================================

    async def search(
        self,
        query: str,
        limit: int = 10,
    ) -> list[TokenData]:
        """
        Search tokens by name or symbol.

        Note: Uses the map endpoint which is limited but free.
        """
        try:
            # Get cryptocurrency map (all tokens)
            data = await self._get(
                f"{CMC_API_URL}/cryptocurrency/map",
                params={"limit": 5000, "sort": "cmc_rank"},  # Get top 5000
            )

            tokens = data.get("data", [])
            query_lower = query.lower()

            # Filter matches
            matches = []
            for t in tokens:
                name = t.get("name", "").lower()
                symbol = t.get("symbol", "").lower()
                slug = t.get("slug", "").lower()

                if query_lower in name or query_lower == symbol or query_lower == slug:
                    matches.append(t)

                if len(matches) >= limit:
                    break

            # Get full data for matches
            results = []
            for match in matches[:limit]:
                full_data = await self.get_token_by_id(match.get("id"))
                if full_data:
                    results.append(full_data)

            return results

        except Exception as e:
            logger.error(f"Error searching for {query}: {e}")
            return []

    async def get_top_tokens(
        self,
        limit: int = 10,
        sort: str = "market_cap",
    ) -> list[TokenData]:
        """
        Get top tokens by market cap.

        Args:
            limit: Number of tokens (max 5000)
            sort: Sort by (market_cap, volume_24h, etc.)

        Returns:
            List of TokenData
        """
        try:
            data = await self._get(
                f"{CMC_API_URL}/cryptocurrency/listings/latest",
                params={"limit": limit, "sort": sort, "convert": "USD"},
            )

            tokens = data.get("data", [])
            return [self._parse_token(t) for t in tokens]

        except Exception as e:
            logger.error(f"Error fetching top tokens: {e}")
            return []

    # =========================================================================
    # Token Metadata
    # =========================================================================

    async def get_token_metadata(self, symbol: str) -> TokenData | None:
        """
        Get full token metadata (description, links, tags).

        Uses more API credits but provides richer data.
        """
        try:
            # First get basic info to find ID
            data = await self._get(
                f"{CMC_API_URL}/cryptocurrency/info",
                params={"symbol": symbol.upper()},
            )

            tokens = data.get("data", {})
            token_list = tokens.get(symbol.upper(), [])
            if not token_list:
                return None

            token_info = token_list[0] if isinstance(token_list, list) else token_list

            # Parse metadata
            result = self._parse_token_info(token_info)

            # Get price data
            price_data = await self.get_token(symbol)
            if price_data:
                result.price_usd = price_data.price_usd
                result.price_change_24h = price_data.price_change_24h
                result.market_cap = price_data.market_cap
                result.volume_24h = price_data.volume_24h
                result.rank = price_data.rank

            return result

        except Exception as e:
            logger.error(f"Error fetching metadata for {symbol}: {e}")
            return None

    # =========================================================================
    # Helper Methods
    # =========================================================================

    def _parse_token(self, data: dict) -> TokenData:
        """Parse token data from API response."""
        quote = data.get("quote", {}).get("USD", {})

        # Extract platform info
        platform = data.get("platform")
        platform_name = platform.get("name") if platform else None
        contract_address = platform.get("token_address") if platform else None

        return TokenData(
            id=data.get("id", 0),
            name=data.get("name", ""),
            symbol=data.get("symbol", ""),
            slug=data.get("slug", ""),
            price_usd=quote.get("price"),
            price_change_1h=quote.get("percent_change_1h"),
            price_change_24h=quote.get("percent_change_24h"),
            price_change_7d=quote.get("percent_change_7d"),
            market_cap=quote.get("market_cap"),
            volume_24h=quote.get("volume_24h"),
            circulating_supply=data.get("circulating_supply"),
            total_supply=data.get("total_supply"),
            max_supply=data.get("max_supply"),
            rank=data.get("cmc_rank"),
            platform=platform_name,
            contract_address=contract_address,
        )

    def _parse_token_info(self, data: dict) -> TokenData:
        """Parse token info/metadata from API response."""
        # Extract URLs
        urls = data.get("urls", {})
        website = urls.get("website", [None])[0]
        twitter = urls.get("twitter", [None])[0]

        # Extract platform info
        platform = data.get("platform")
        platform_name = platform.get("name") if platform else None
        contract_address = platform.get("token_address") if platform else None

        return TokenData(
            id=data.get("id", 0),
            name=data.get("name", ""),
            symbol=data.get("symbol", ""),
            slug=data.get("slug", ""),
            logo=data.get("logo"),
            website=website,
            twitter=twitter,
            description=data.get("description"),
            tags=data.get("tags", []) or [],
            platform=platform_name,
            contract_address=contract_address,
            date_added=self._parse_date(data.get("date_added")),
        )

    def _parse_date(self, date_str: str | None) -> datetime | None:
        """Parse ISO date string."""
        if not date_str:
            return None
        try:
            return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        except Exception:
            return None


# =============================================================================
# Convenience Functions
# =============================================================================

async def get_token_price(symbol: str) -> TokenData | None:
    """Get token price data."""
    async with CoinMarketCapClient() as client:
        return await client.get_token(symbol)


async def get_token_by_contract(
    platform: str,
    contract_address: str,
) -> TokenData | None:
    """Get token by contract address."""
    async with CoinMarketCapClient() as client:
        return await client.get_by_contract(platform, contract_address)


async def search_tokens(query: str, limit: int = 5) -> list[TokenData]:
    """Search for tokens by name."""
    async with CoinMarketCapClient() as client:
        return await client.search(query, limit)


# =============================================================================
# CLI Test
# =============================================================================

if __name__ == "__main__":
    async def main():
        print("=" * 70)
        print("CoinMarketCap API Test (FREE - 10K calls/month)")
        print("=" * 70)

        async with CoinMarketCapClient() as client:
            # Test 1: Get token by symbol
            print("\n[1] Get token by symbol: ETH")
            eth = await client.get_token("ETH")
            if eth:
                print(f"    Name: {eth.name}")
                print(f"    Price: {eth.format_price()}")
                print(f"    24h Change: {eth.format_change_24h()}")
                print(f"    Market Cap: {eth.format_market_cap()}")
                print(f"    Rank: #{eth.rank}")

            # Test 2: Get token by slug
            print("\n[2] Get token by slug: 'aave'")
            aave = await client.get_token_by_slug("aave")
            if aave:
                print(f"    {aave.name}: {aave.format_price()} ({aave.format_change_24h()})")

            # Test 3: Top 5 tokens
            print("\n[3] Top 5 tokens by market cap:")
            top = await client.get_top_tokens(limit=5)
            for t in top:
                print(f"    #{t.rank} {t.symbol}: {t.format_price()} - {t.format_market_cap()}")

            # Test 4: Multiple tokens
            test_tokens = ["ETH", "BTC", "SOL", "AAVE", "UNI"]
            print(f"\n[4] Testing {len(test_tokens)} tokens:")
            for symbol in test_tokens:
                t = await client.get_token(symbol)
                if t:
                    print(f"    ✓ {t.symbol}: {t.format_price()} ({t.format_change_24h()})")
                else:
                    print(f"    ✗ {symbol}: NOT FOUND")

            # Test 5: Contract address lookup (AAVE on Ethereum)
            print("\n[5] Contract address lookup: AAVE")
            aave_contract = "0x7Fc66500c84A76Ad7e9c93437bFc5Ac33E2DDaE9"
            aave_by_contract = await client.get_by_contract("ethereum", aave_contract)
            if aave_by_contract:
                print(f"    Found: {aave_by_contract.name} ({aave_by_contract.symbol})")
                print(f"    Price: {aave_by_contract.format_price()}")

        print("\n" + "=" * 70)
        print("CoinMarketCap client working!")

    asyncio.run(main())
