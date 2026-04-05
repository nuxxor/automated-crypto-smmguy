"""
Project Resolver - Name Disambiguation

Resolves project names to canonical identifiers across multiple data sources.
Handles ambiguous names, typos, and contract address lookups.

Usage:
    resolver = ProjectResolver()

    # Resolve by name
    project = await resolver.resolve("aave")

    # Resolve by contract address
    project = await resolver.resolve_by_contract("ethereum", "0x7Fc66500c84A76Ad7e9c93437bFc5Ac33E2DDaE9")
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from src.data.defillama import DefiLlamaClient, ProtocolMetrics
from src.data.coinmarketcap import CoinMarketCapClient, TokenData

logger = logging.getLogger(__name__)


@dataclass
class ResolvedProject:
    """A resolved project with data from multiple sources."""

    # Core identifiers
    name: str
    symbol: str | None = None

    # DefiLlama data
    defillama_slug: str | None = None
    tvl: float | None = None
    category: str | None = None
    chains: list[str] = field(default_factory=list)

    # CMC data
    cmc_id: int | None = None
    price_usd: float | None = None
    market_cap: float | None = None
    price_change_24h: float | None = None

    # Contract info
    platform: str | None = None  # e.g., "Ethereum"
    contract_address: str | None = None

    # Metadata
    website: str | None = None
    twitter: str | None = None
    description: str | None = None
    logo: str | None = None

    # Resolution info
    confidence: float = 1.0  # 0.0-1.0, lower if ambiguous
    alternatives: list[str] = field(default_factory=list)  # Other possible matches

    def format_summary(self) -> str:
        """Format a summary for display."""
        parts = [f"**{self.name}**"]

        if self.symbol:
            parts[0] += f" ({self.symbol})"

        if self.price_usd:
            if self.price_usd >= 1:
                parts.append(f"Price: ${self.price_usd:,.2f}")
            else:
                parts.append(f"Price: ${self.price_usd:.6f}")

        if self.tvl:
            if self.tvl >= 1_000_000_000:
                parts.append(f"TVL: ${self.tvl / 1_000_000_000:.2f}B")
            elif self.tvl >= 1_000_000:
                parts.append(f"TVL: ${self.tvl / 1_000_000:.2f}M")

        if self.market_cap:
            if self.market_cap >= 1_000_000_000:
                parts.append(f"MCap: ${self.market_cap / 1_000_000_000:.2f}B")
            elif self.market_cap >= 1_000_000:
                parts.append(f"MCap: ${self.market_cap / 1_000_000:.2f}M")

        if self.category:
            parts.append(f"Category: {self.category}")

        return " | ".join(parts)


class ProjectResolver:
    """
    Resolves project names to canonical identifiers.

    Resolution priority:
    1. Exact match in DefiLlama (most DeFi projects)
    2. Exact match in CMC (tokens/prices)
    3. Fuzzy match with confirmation
    4. Contract address lookup (definitive)
    """

    def __init__(self):
        self._defillama: DefiLlamaClient | None = None
        self._cmc: CoinMarketCapClient | None = None

    async def __aenter__(self) -> "ProjectResolver":
        self._defillama = DefiLlamaClient()
        await self._defillama.__aenter__()

        try:
            self._cmc = CoinMarketCapClient()
            await self._cmc.__aenter__()
        except ValueError:
            # CMC API key not set, continue without it
            logger.warning("CMC API key not set, price data will be unavailable")
            self._cmc = None

        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._defillama:
            await self._defillama.__aexit__(*args)
        if self._cmc:
            await self._cmc.__aexit__(*args)

    async def resolve(
        self,
        name: str,
        require_exact: bool = False,
    ) -> ResolvedProject | None:
        """
        Resolve a project name to canonical data.

        Args:
            name: Project name, symbol, or slug
            require_exact: If True, only return exact matches

        Returns:
            ResolvedProject or None if not found
        """
        name_lower = name.lower().strip()

        # Try DefiLlama first (most DeFi data)
        defillama_match = await self._resolve_defillama(name_lower)

        # Try CMC for price data
        cmc_match = await self._resolve_cmc(name_lower)

        # Combine results
        if defillama_match and cmc_match:
            return self._merge_results(defillama_match, cmc_match)
        elif defillama_match:
            return defillama_match
        elif cmc_match:
            return cmc_match

        # No exact match - try fuzzy search
        if not require_exact:
            return await self._fuzzy_resolve(name_lower)

        return None

    async def resolve_by_contract(
        self,
        platform: str,
        contract_address: str,
    ) -> ResolvedProject | None:
        """
        Resolve project by contract address (most reliable).

        Args:
            platform: Blockchain platform (ethereum, bsc, solana, etc.)
            contract_address: Token contract address

        Returns:
            ResolvedProject with high confidence
        """
        if not self._cmc:
            logger.warning("CMC client not available for contract lookup")
            return None

        try:
            token = await self._cmc.get_by_contract(platform, contract_address)
            if token:
                project = self._token_to_project(token)
                project.confidence = 1.0  # Contract lookup is definitive
                project.platform = platform
                project.contract_address = contract_address

                # Also get DefiLlama data if available
                dl_match = await self._resolve_defillama(token.slug)
                if dl_match:
                    return self._merge_results(dl_match, project)

                return project
        except Exception as e:
            logger.error(f"Contract lookup failed: {e}")

        return None

    async def search(
        self,
        query: str,
        limit: int = 5,
    ) -> list[ResolvedProject]:
        """
        Search for projects matching a query.

        Returns multiple possible matches for user selection.
        """
        results: list[ResolvedProject] = []
        seen_names: set[str] = set()

        # Search DefiLlama
        if self._defillama:
            try:
                dl_results = await self._defillama.search_protocol(query, limit=limit)
                for r in dl_results:
                    name = r.get("name", "").lower()
                    if name not in seen_names:
                        seen_names.add(name)
                        project = self._protocol_dict_to_project(r)
                        results.append(project)
            except Exception as e:
                logger.warning(f"DefiLlama search failed: {e}")

        # Search CMC
        if self._cmc and len(results) < limit:
            try:
                cmc_results = await self._cmc.search(query, limit=limit - len(results))
                for token in cmc_results:
                    name = token.name.lower()
                    if name not in seen_names:
                        seen_names.add(name)
                        project = self._token_to_project(token)
                        results.append(project)
            except Exception as e:
                logger.warning(f"CMC search failed: {e}")

        return results[:limit]

    async def _resolve_defillama(self, name: str) -> ResolvedProject | None:
        """Try to resolve via DefiLlama."""
        if not self._defillama:
            return None

        try:
            # Try direct protocol lookup
            protocol = await self._defillama.get_protocol(name)
            if protocol:
                return self._protocol_to_project(protocol)

            # Try search
            results = await self._defillama.search_protocol(name, limit=1)
            if results:
                # Check if it's a close match
                first = results[0]
                first_name = first.get("name", "").lower()
                first_slug = first.get("slug", "").lower()

                if name == first_name or name == first_slug:
                    protocol = await self._defillama.get_protocol(first_slug)
                    if protocol:
                        return self._protocol_to_project(protocol)
        except Exception as e:
            logger.warning(f"DefiLlama resolve failed: {e}")

        return None

    async def _resolve_cmc(self, name: str) -> ResolvedProject | None:
        """Try to resolve via CMC."""
        if not self._cmc:
            return None

        try:
            # Try by symbol first (most common)
            token = await self._cmc.get_token(name.upper())
            if token:
                return self._token_to_project(token)

            # Try by slug
            token = await self._cmc.get_token_by_slug(name)
            if token:
                return self._token_to_project(token)
        except Exception as e:
            logger.warning(f"CMC resolve failed: {e}")

        return None

    async def _fuzzy_resolve(self, name: str) -> ResolvedProject | None:
        """Fuzzy search when exact match fails."""
        results = await self.search(name, limit=3)

        if not results:
            return None

        # If only one result, use it with lower confidence
        if len(results) == 1:
            results[0].confidence = 0.8
            return results[0]

        # Multiple results - return first with alternatives
        first = results[0]
        first.confidence = 0.6
        first.alternatives = [r.name for r in results[1:]]
        return first

    def _protocol_to_project(self, protocol: ProtocolMetrics) -> ResolvedProject:
        """Convert DefiLlama protocol to ResolvedProject."""
        return ResolvedProject(
            name=protocol.name,
            symbol=protocol.symbol,
            defillama_slug=protocol.slug,
            tvl=protocol.tvl,
            category=protocol.category,
            chains=protocol.chains,
            website=protocol.url,
            twitter=protocol.twitter,
            description=protocol.description,
            logo=protocol.logo,
        )

    def _protocol_dict_to_project(self, data: dict) -> ResolvedProject:
        """Convert DefiLlama protocol dict to ResolvedProject."""
        return ResolvedProject(
            name=data.get("name", ""),
            symbol=data.get("symbol"),
            defillama_slug=data.get("slug"),
            tvl=data.get("tvl"),
            category=data.get("category"),
            chains=data.get("chains", []),
        )

    def _token_to_project(self, token: TokenData) -> ResolvedProject:
        """Convert CMC token to ResolvedProject."""
        return ResolvedProject(
            name=token.name,
            symbol=token.symbol,
            cmc_id=token.id,
            price_usd=token.price_usd,
            market_cap=token.market_cap,
            price_change_24h=token.price_change_24h,
            platform=token.platform,
            contract_address=token.contract_address,
            website=token.website,
            twitter=token.twitter,
            description=token.description,
            logo=token.logo,
        )

    def _merge_results(
        self,
        defillama: ResolvedProject,
        cmc: ResolvedProject,
    ) -> ResolvedProject:
        """Merge DefiLlama and CMC data into one project."""
        # Start with DefiLlama (has more DeFi-specific data)
        merged = ResolvedProject(
            name=defillama.name or cmc.name,
            symbol=defillama.symbol or cmc.symbol,
            defillama_slug=defillama.defillama_slug,
            tvl=defillama.tvl,
            category=defillama.category,
            chains=defillama.chains,
            cmc_id=cmc.cmc_id,
            price_usd=cmc.price_usd,
            market_cap=cmc.market_cap,
            price_change_24h=cmc.price_change_24h,
            platform=cmc.platform or defillama.platform,
            contract_address=cmc.contract_address or defillama.contract_address,
            website=defillama.website or cmc.website,
            twitter=defillama.twitter or cmc.twitter,
            description=defillama.description or cmc.description,
            logo=defillama.logo or cmc.logo,
            confidence=1.0,
        )
        return merged


# =============================================================================
# Convenience Functions
# =============================================================================

async def resolve_project(name: str) -> ResolvedProject | None:
    """Resolve a project by name."""
    async with ProjectResolver() as resolver:
        return await resolver.resolve(name)


async def resolve_by_contract(
    platform: str,
    contract_address: str,
) -> ResolvedProject | None:
    """Resolve a project by contract address."""
    async with ProjectResolver() as resolver:
        return await resolver.resolve_by_contract(platform, contract_address)


async def search_projects(query: str, limit: int = 5) -> list[ResolvedProject]:
    """Search for projects by name."""
    async with ProjectResolver() as resolver:
        return await resolver.search(query, limit)


# =============================================================================
# CLI Test
# =============================================================================

if __name__ == "__main__":
    async def main():
        print("=" * 70)
        print("Project Resolver Test")
        print("=" * 70)

        async with ProjectResolver() as resolver:
            # Test 1: Exact matches
            print("\n[1] Exact name resolution:")
            test_names = ["aave", "uniswap", "ETH", "eigenlayer", "lido"]

            for name in test_names:
                project = await resolver.resolve(name)
                if project:
                    print(f"  {name:12} -> {project.format_summary()}")
                else:
                    print(f"  {name:12} -> NOT FOUND")

            # Test 2: Ambiguous names
            print("\n[2] Ambiguous name search:")
            search_terms = ["uni", "layer", "swap"]

            for term in search_terms:
                results = await resolver.search(term, limit=3)
                print(f"  '{term}' matches:")
                for r in results:
                    print(f"    - {r.name} ({r.symbol or 'N/A'})")

            # Test 3: Contract address lookup
            print("\n[3] Contract address lookup (AAVE on Ethereum):")
            aave_contract = "0x7Fc66500c84A76Ad7e9c93437bFc5Ac33E2DDaE9"
            project = await resolver.resolve_by_contract("ethereum", aave_contract)
            if project:
                print(f"  {project.format_summary()}")
                print(f"  Confidence: {project.confidence}")
            else:
                print("  NOT FOUND")

        print("\n" + "=" * 70)
        print("Project Resolver working!")

    asyncio.run(main())
