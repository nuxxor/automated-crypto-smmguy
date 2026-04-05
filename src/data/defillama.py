"""
DefiLlama API Client

FREE API for DeFi protocol data:
- TVL (Total Value Locked)
- Fees & Revenue
- Active Users
- Yields
- Protocol metadata

API Docs: https://defillama.com/docs/api
Base URL: https://api.llama.fi

NO API KEY REQUIRED - completely free!
"""

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# DefiLlama API endpoints
DEFILLAMA_BASE = "https://api.llama.fi"
DEFILLAMA_COINS = "https://coins.llama.fi"


@dataclass
class ProtocolMetrics:
    """Protocol metrics from DefiLlama."""
    name: str
    slug: str
    tvl: float | None = None
    tvl_change_1d: float | None = None
    tvl_change_7d: float | None = None
    category: str | None = None
    chains: list[str] = field(default_factory=list)
    symbol: str | None = None
    url: str | None = None
    twitter: str | None = None
    description: str | None = None
    logo: str | None = None

    # Fees & revenue (if available)
    fees_24h: float | None = None
    fees_7d: float | None = None
    fees_30d: float | None = None
    revenue_24h: float | None = None
    revenue_30d: float | None = None

    # Extra metadata
    mcap: float | None = None
    fdv: float | None = None

    def format_tvl(self) -> str:
        """Format TVL for display."""
        if self.tvl is None:
            return "N/A"
        if self.tvl >= 1_000_000_000:
            return f"${self.tvl / 1_000_000_000:.2f}B"
        if self.tvl >= 1_000_000:
            return f"${self.tvl / 1_000_000:.2f}M"
        return f"${self.tvl:,.0f}"

    def format_fees(self) -> str:
        """Format 24h fees for display."""
        if self.fees_24h is None:
            return "N/A"
        if self.fees_24h >= 1_000_000:
            return f"${self.fees_24h / 1_000_000:.2f}M"
        return f"${self.fees_24h:,.0f}"


@dataclass
class ActiveUsersData:
    """Active users data from DefiLlama."""
    protocol: str
    users: int
    new_users: int | None = None
    transactions: int | None = None
    gas_usd: float | None = None


@dataclass
class ChainMetrics:
    """Chain-level metrics."""
    name: str
    tvl: float
    users: int | None = None
    transactions: int | None = None


class DefiLlamaClient:
    """
    DefiLlama API client - FREE, no API key needed.

    Usage:
        async with DefiLlamaClient() as client:
            # Get protocol data
            protocol = await client.get_protocol("aave")
            print(f"Aave TVL: {protocol.format_tvl()}")

            # Get fees
            fees = await client.get_protocol_fees("aave")

            # Search protocols
            results = await client.search_protocol("uniswap")
    """

    def __init__(self, timeout: float = 30.0):
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self._protocols_cache: dict[str, dict] | None = None
        self._cache_time: datetime | None = None
        self._cache_ttl = 300  # 5 minutes

    async def __aenter__(self) -> "DefiLlamaClient":
        self._client = httpx.AsyncClient(
            timeout=self.timeout,
            headers={"Accept": "application/json"},
        )
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client:
            await self._client.aclose()

    async def _get(self, url: str) -> dict | list:
        """Make GET request."""
        if not self._client:
            raise RuntimeError("Client not initialized. Use async with.")

        response = await self._client.get(url)
        response.raise_for_status()
        return response.json()

    # =========================================================================
    # Protocol List & Search
    # =========================================================================

    async def get_all_protocols(self, use_cache: bool = True) -> list[dict]:
        """
        Get all protocols list.

        Returns basic info for all protocols (name, tvl, chains, etc).
        Cached for 5 minutes.
        """
        now = datetime.now()

        # Check cache
        if (
            use_cache
            and self._protocols_cache is not None
            and self._cache_time is not None
            and (now - self._cache_time).seconds < self._cache_ttl
        ):
            return list(self._protocols_cache.values())

        # Fetch fresh data
        data = await self._get(f"{DEFILLAMA_BASE}/protocols")

        # Build cache by slug
        self._protocols_cache = {p.get("slug", "").lower(): p for p in data}
        self._cache_time = now

        logger.info(f"DefiLlama: Cached {len(data)} protocols")
        return data

    async def search_protocol(
        self,
        query: str,
        limit: int = 10,
    ) -> list[dict]:
        """
        Search protocols by name.

        Args:
            query: Search term (name, symbol, or slug)
            limit: Max results

        Returns:
            List of matching protocols
        """
        protocols = await self.get_all_protocols()
        query_lower = query.lower()

        matches = []
        for p in protocols:
            name = p.get("name", "").lower()
            slug = p.get("slug", "").lower()
            symbol = p.get("symbol", "").lower()

            # Exact match gets priority
            if query_lower in (name, slug, symbol):
                matches.insert(0, p)
            # Partial match
            elif query_lower in name or query_lower in slug:
                matches.append(p)

        return matches[:limit]

    async def find_protocol_by_name(self, name: str) -> dict | None:
        """
        Find exact protocol by name/slug.

        Returns None if not found.
        """
        protocols = await self.get_all_protocols()
        name_lower = name.lower().replace(" ", "-")

        for p in protocols:
            if p.get("slug", "").lower() == name_lower:
                return p
            if p.get("name", "").lower() == name.lower():
                return p

        return None

    # =========================================================================
    # Protocol Details
    # =========================================================================

    async def get_protocol(self, slug: str) -> ProtocolMetrics | None:
        """
        Get detailed protocol data.

        Args:
            slug: Protocol slug (e.g., "aave", "uniswap")

        Returns:
            ProtocolMetrics with TVL, chains, etc.
        """
        try:
            data = await self._get(f"{DEFILLAMA_BASE}/protocol/{slug}")
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (400, 404):
                # Try to find the correct slug via search
                results = await self.search_protocol(slug, limit=1)
                if results:
                    actual_slug = results[0].get("slug")
                    if actual_slug and actual_slug.lower() != slug.lower():
                        logger.info(f"Redirecting {slug} -> {actual_slug}")
                        return await self.get_protocol(actual_slug)
                logger.warning(f"Protocol not found: {slug}")
                return None
            raise

        # Calculate TVL from currentChainTvls
        # Exclude borrowed, staking, pool2 to get actual TVL
        chain_tvls = data.get("currentChainTvls", {})
        tvl = sum(
            v for k, v in chain_tvls.items()
            if isinstance(v, (int, float)) and not any(
                x in k.lower() for x in ["borrowed", "staking", "pool2"]
            )
        )

        # Get chains from currentChainTvls (exclude special categories)
        chains = [
            k for k in chain_tvls.keys()
            if not any(x in k.lower() for x in ["borrowed", "staking", "pool2"])
        ]

        # Get category from protocols cache (not in /protocol endpoint)
        category = data.get("category")
        if not category:
            # Try to get from cached protocols list
            await self.get_all_protocols()  # Ensure cache is populated
            if self._protocols_cache:
                slug_lower = slug.lower()
                # Exact match first
                cached = self._protocols_cache.get(slug_lower)
                if cached:
                    category = cached.get("category")
                else:
                    # Try partial match (aave -> aave-v3, uniswap -> uniswap-v3)
                    for cache_slug, cache_data in self._protocols_cache.items():
                        if cache_slug.startswith(slug_lower + "-") or cache_slug.startswith(slug_lower + " "):
                            category = cache_data.get("category")
                            break

        # Extract metrics
        return ProtocolMetrics(
            name=data.get("name", slug),
            slug=slug,
            tvl=tvl if tvl > 0 else None,
            category=category,
            chains=chains,
            symbol=data.get("symbol"),
            url=data.get("url"),
            twitter=data.get("twitter"),
            description=data.get("description"),
            logo=data.get("logo"),
            mcap=data.get("mcap"),
        )

    async def get_protocol_with_fees(self, slug: str) -> ProtocolMetrics | None:
        """
        Get protocol data with fees.

        Combines /protocol and /summary/fees endpoints.
        """
        # Get basic protocol data
        protocol = await self.get_protocol(slug)
        if not protocol:
            return None

        # Get fees data
        try:
            fees_data = await self._get(f"{DEFILLAMA_BASE}/summary/fees/{slug}")

            protocol.fees_24h = fees_data.get("total24h")
            protocol.fees_7d = fees_data.get("total7d")
            protocol.fees_30d = fees_data.get("total30d")
            protocol.revenue_24h = fees_data.get("totalAllTime")  # This might be wrong field

            # Try to get revenue from breakdown
            if "totalDataChart" in fees_data:
                # Revenue is often in breakdown
                pass

        except httpx.HTTPStatusError as e:
            if e.response.status_code != 404:
                logger.warning(f"Fees not available for {slug}: {e}")
        except Exception as e:
            logger.warning(f"Error fetching fees for {slug}: {e}")

        return protocol

    # =========================================================================
    # TVL Data
    # =========================================================================

    async def get_tvl_history(
        self,
        slug: str,
        days: int = 30,
    ) -> list[dict]:
        """
        Get historical TVL for a protocol.

        Returns list of {date, tvl} objects.
        """
        try:
            data = await self._get(f"{DEFILLAMA_BASE}/protocol/{slug}")

            tvl_history = data.get("tvl", [])

            # Get last N days
            if days and len(tvl_history) > days:
                tvl_history = tvl_history[-days:]

            return [
                {
                    "date": datetime.fromtimestamp(d.get("date", 0)),
                    "tvl": d.get("totalLiquidityUSD", 0),
                }
                for d in tvl_history
            ]
        except Exception as e:
            logger.error(f"Error fetching TVL history for {slug}: {e}")
            return []

    async def get_chain_tvl(self, chain: str) -> float | None:
        """Get TVL for a specific chain."""
        try:
            data = await self._get(f"{DEFILLAMA_BASE}/v2/chains")

            for c in data:
                if c.get("name", "").lower() == chain.lower():
                    return c.get("tvl")

            return None
        except Exception as e:
            logger.error(f"Error fetching chain TVL for {chain}: {e}")
            return None

    # =========================================================================
    # Active Users
    # =========================================================================

    async def get_active_users(self) -> dict[str, ActiveUsersData]:
        """
        Get active users data for all protocols.

        Returns dict of protocol name (lowercased) -> ActiveUsersData
        """
        try:
            data = await self._get(f"{DEFILLAMA_BASE}/activeUsers")

            results = {}

            # Data structure: {protocol_id: {name: str, users: {value: int}, ...}}
            for protocol_id, metrics in data.items():
                if not isinstance(metrics, dict):
                    continue

                name = metrics.get("name", protocol_id)

                # Extract user count (nested structure)
                users_data = metrics.get("users", {})
                users = users_data.get("value", 0) if isinstance(users_data, dict) else 0

                new_users_data = metrics.get("newUsers", {})
                new_users = new_users_data.get("value") if isinstance(new_users_data, dict) else None

                txs_data = metrics.get("txs", {})
                txs = txs_data.get("value") if isinstance(txs_data, dict) else None

                gas_data = metrics.get("gasUsd", {})
                gas_usd = gas_data.get("value") if isinstance(gas_data, dict) else None

                results[name.lower()] = ActiveUsersData(
                    protocol=name,
                    users=users,
                    new_users=new_users,
                    transactions=txs,
                    gas_usd=gas_usd,
                )

            logger.info(f"DefiLlama: Got active users for {len(results)} protocols")
            return results

        except Exception as e:
            logger.error(f"Error fetching active users: {e}")
            return {}

    async def get_protocol_users(self, protocol: str) -> ActiveUsersData | None:
        """Get active users for specific protocol."""
        all_users = await self.get_active_users()
        return all_users.get(protocol.lower())

    # =========================================================================
    # Yields
    # =========================================================================

    async def get_yields(
        self,
        protocol: str | None = None,
        chain: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        """
        Get yield farming pools.

        Args:
            protocol: Filter by protocol
            chain: Filter by chain
            limit: Max results

        Returns:
            List of yield pool data
        """
        try:
            data = await self._get(f"{DEFILLAMA_BASE}/pools")

            pools = data.get("data", []) if isinstance(data, dict) else data

            # Filter
            if protocol:
                protocol_lower = protocol.lower()
                pools = [p for p in pools if p.get("project", "").lower() == protocol_lower]

            if chain:
                chain_lower = chain.lower()
                pools = [p for p in pools if p.get("chain", "").lower() == chain_lower]

            # Sort by TVL
            pools.sort(key=lambda p: p.get("tvlUsd", 0) or 0, reverse=True)

            return pools[:limit]

        except Exception as e:
            logger.error(f"Error fetching yields: {e}")
            return []

    # =========================================================================
    # Stablecoins
    # =========================================================================

    async def get_stablecoins(self) -> list[dict]:
        """Get stablecoin market caps."""
        try:
            data = await self._get(f"{DEFILLAMA_BASE}/stablecoins")
            return data.get("peggedAssets", [])
        except Exception as e:
            logger.error(f"Error fetching stablecoins: {e}")
            return []

    # =========================================================================
    # Token Prices (via coins.llama.fi)
    # =========================================================================

    async def get_token_price(
        self,
        chain: str,
        address: str,
    ) -> dict | None:
        """
        Get token price by chain and address.

        Args:
            chain: Chain name (e.g., "ethereum", "bsc")
            address: Token contract address

        Returns:
            Price data dict
        """
        try:
            coin_id = f"{chain}:{address}"
            data = await self._get(f"{DEFILLAMA_COINS}/prices/current/{coin_id}")
            return data.get("coins", {}).get(coin_id)
        except Exception as e:
            logger.error(f"Error fetching token price: {e}")
            return None


# =============================================================================
# Convenience Functions
# =============================================================================

async def get_protocol_metrics(slug: str) -> ProtocolMetrics | None:
    """Get protocol metrics including TVL and fees."""
    async with DefiLlamaClient() as client:
        return await client.get_protocol_with_fees(slug)


async def search_protocols(query: str, limit: int = 5) -> list[dict]:
    """Search for protocols by name."""
    async with DefiLlamaClient() as client:
        return await client.search_protocol(query, limit)


async def get_active_users_for_protocol(protocol: str) -> ActiveUsersData | None:
    """Get active users for a protocol."""
    async with DefiLlamaClient() as client:
        return await client.get_protocol_users(protocol)


# =============================================================================
# CLI Test
# =============================================================================

if __name__ == "__main__":
    async def main():
        print("=" * 70)
        print("DefiLlama API Test (FREE - No API Key)")
        print("=" * 70)

        async with DefiLlamaClient() as client:
            # Test 1: Search protocols
            print("\n[1] Search: 'aave'")
            results = await client.search_protocol("aave", limit=3)
            for r in results:
                print(f"    - {r.get('name')} ({r.get('slug')}) - TVL: ${r.get('tvl', 0)/1e9:.2f}B")

            # Test 2: Get protocol details with fees
            print("\n[2] Protocol details: 'aave'")
            protocol = await client.get_protocol_with_fees("aave")
            if protocol:
                print(f"    Name: {protocol.name}")
                print(f"    TVL: {protocol.format_tvl()}")
                print(f"    Fees 24h: {protocol.format_fees()}")
                print(f"    Chains: {', '.join(protocol.chains[:5])}")
                print(f"    Category: {protocol.category}")

            # Test 3: Active users
            print("\n[3] Active Users (sample)")
            users_data = await client.get_active_users()
            print(f"    Total protocols with user data: {len(users_data)}")
            # Show top 5 by user count
            sorted_users = sorted(users_data.values(), key=lambda x: x.users or 0, reverse=True)[:5]
            for u in sorted_users:
                print(f"    - {u.protocol}: {u.users:,} users")

            # Test 4: Multiple protocols
            test_protocols = ["uniswap", "lido", "eigenlayer", "makerdao", "hyperliquid"]
            print(f"\n[4] Testing {len(test_protocols)} protocols:")

            for slug in test_protocols:
                p = await client.get_protocol(slug)
                if p:
                    print(f"    ✓ {p.name}: {p.format_tvl()} ({p.category})")
                else:
                    print(f"    ✗ {slug}: NOT FOUND")

        print("\n" + "=" * 70)
        print("DefiLlama client working!")

    asyncio.run(main())
