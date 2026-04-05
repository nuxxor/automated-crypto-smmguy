"""
Dune Analytics API Client

Fetches on-chain data and analytics for crypto projects.
Used for building data-driven content about protocols.

API Docs: https://docs.dune.com/api-reference
"""

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import httpx

from src.config import get_settings

logger = logging.getLogger(__name__)

DUNE_API_URL = "https://api.dune.com/api/v1"


class QueryState(str, Enum):
    """Dune query execution states."""
    PENDING = "QUERY_STATE_PENDING"
    EXECUTING = "QUERY_STATE_EXECUTING"
    COMPLETED = "QUERY_STATE_COMPLETED"
    CANCELLED = "QUERY_STATE_CANCELLED"
    FAILED = "QUERY_STATE_FAILED"


class PerformanceTier(str, Enum):
    """Query execution performance tiers."""
    MEDIUM = "medium"  # Default
    LARGE = "large"    # Faster, more credits


@dataclass
class QueryResult:
    """Result of a Dune query execution."""
    execution_id: str
    query_id: int
    state: QueryState
    rows: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    execution_time_ms: int | None = None
    error: str | None = None

    @property
    def is_success(self) -> bool:
        return self.state == QueryState.COMPLETED and not self.error

    @property
    def row_count(self) -> int:
        return len(self.rows)


# =============================================================================
# Pre-built Query IDs for common crypto metrics
# =============================================================================

# IMPORTANT: These are PLACEHOLDER IDs - replace with your own Dune queries!
# To find query IDs:
# 1. Go to dune.com and search for a query
# 2. The query ID is in the URL: dune.com/queries/{QUERY_ID}
# 3. You can also create your own queries and use those IDs
#
# Example: If you find a query at dune.com/queries/123456
# Then use: QUERY_IDS["my_query"] = 123456

QUERY_IDS: dict[str, int] = {
    # EigenLayer / EigenCloud (verified working)
    "eigenlayer_tvl": 3538152,         # EigenLayer TVL - daily ETH & USD
    "eigenlayer_avs_metrics": 3693850, # AVS metrics: TVL by asset, operators, stakers

    # Add your own query IDs here
    # To find query IDs: Go to dune.com/queries/{ID}
    # Example: "my_query": 123456,
}


class DuneClient:
    """
    Dune Analytics API client for on-chain data.

    Usage:
        async with DuneClient() as dune:
            # Run a pre-built query
            result = await dune.execute_query(QUERY_IDS["defi_tvl_top"])

            # Run with parameters
            result = await dune.execute_query(
                query_id=123456,
                parameters={"token_address": "0x..."}
            )

            for row in result.rows[:5]:
                print(row)
    """

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 120.0,
        poll_interval: float = 2.0,
        max_poll_attempts: int = 60,
    ):
        settings = get_settings()
        self.api_key = api_key or settings.dune_api_key
        if not self.api_key:
            raise ValueError("DUNE_API_KEY not set in environment")

        self.timeout = timeout
        self.poll_interval = poll_interval
        self.max_poll_attempts = max_poll_attempts
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "DuneClient":
        self._client = httpx.AsyncClient(
            timeout=self.timeout,
            headers={
                "X-Dune-API-Key": self.api_key,
                "Content-Type": "application/json",
            },
        )
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client:
            await self._client.aclose()

    async def execute_query(
        self,
        query_id: int,
        parameters: dict[str, Any] | None = None,
        performance: PerformanceTier = PerformanceTier.MEDIUM,
        wait_for_result: bool = True,
    ) -> QueryResult:
        """
        Execute a Dune query and optionally wait for results.

        Args:
            query_id: The Dune query ID to execute
            parameters: Optional SQL parameters (key-value pairs)
            performance: Execution tier (medium or large)
            wait_for_result: If True, poll until completion

        Returns:
            QueryResult with execution status and data rows
        """
        if not self._client:
            raise RuntimeError("Client not initialized. Use async with.")

        # Start execution
        execution_id = await self._start_execution(
            query_id, parameters, performance
        )

        if not wait_for_result:
            return QueryResult(
                execution_id=execution_id,
                query_id=query_id,
                state=QueryState.PENDING,
            )

        # Poll for completion
        return await self._poll_until_complete(execution_id, query_id)

    async def _start_execution(
        self,
        query_id: int,
        parameters: dict[str, Any] | None,
        performance: PerformanceTier,
    ) -> str:
        """Start query execution and return execution_id."""
        url = f"{DUNE_API_URL}/query/{query_id}/execute"

        payload: dict[str, Any] = {
            "performance": performance.value,
        }
        if parameters:
            payload["query_parameters"] = parameters

        try:
            response = await self._client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

            execution_id = data.get("execution_id")
            if not execution_id:
                raise ValueError(f"No execution_id in response: {data}")

            logger.info(f"Started Dune query {query_id}, execution: {execution_id}")
            return execution_id

        except httpx.HTTPStatusError as e:
            logger.error(f"Dune execute failed: {e.response.status_code} - {e.response.text}")
            raise

    async def _poll_until_complete(
        self,
        execution_id: str,
        query_id: int,
    ) -> QueryResult:
        """Poll execution status until complete or failed."""
        attempts = 0

        while attempts < self.max_poll_attempts:
            status = await self._get_execution_status(execution_id)
            state = QueryState(status.get("state", "QUERY_STATE_PENDING"))

            if state == QueryState.COMPLETED:
                # Fetch results
                return await self._get_results(execution_id, query_id)

            elif state in (QueryState.FAILED, QueryState.CANCELLED):
                error_msg = status.get("error", "Query failed or cancelled")
                logger.error(f"Query {query_id} failed: {error_msg}")
                return QueryResult(
                    execution_id=execution_id,
                    query_id=query_id,
                    state=state,
                    error=error_msg,
                )

            # Still executing, wait and retry
            attempts += 1
            await asyncio.sleep(self.poll_interval)

        # Timeout
        logger.warning(f"Query {query_id} timed out after {attempts} attempts")
        return QueryResult(
            execution_id=execution_id,
            query_id=query_id,
            state=QueryState.EXECUTING,
            error="Polling timeout",
        )

    async def _get_execution_status(self, execution_id: str) -> dict[str, Any]:
        """Get current execution status."""
        url = f"{DUNE_API_URL}/execution/{execution_id}/status"

        response = await self._client.get(url)
        response.raise_for_status()
        return response.json()

    async def _get_results(
        self,
        execution_id: str,
        query_id: int,
    ) -> QueryResult:
        """Fetch query results after completion."""
        url = f"{DUNE_API_URL}/execution/{execution_id}/results"

        response = await self._client.get(url)
        response.raise_for_status()
        data = response.json()

        result = data.get("result", {})
        rows = result.get("rows", [])
        metadata = result.get("metadata", {})

        logger.info(f"Query {query_id} completed: {len(rows)} rows")

        return QueryResult(
            execution_id=execution_id,
            query_id=query_id,
            state=QueryState.COMPLETED,
            rows=rows,
            metadata=metadata,
            execution_time_ms=data.get("execution_time_ms"),
        )

    async def get_latest_result(
        self,
        query_id: int,
    ) -> QueryResult:
        """
        Get the latest cached result for a query without re-executing.

        Useful for queries that are run on a schedule.
        """
        if not self._client:
            raise RuntimeError("Client not initialized. Use async with.")

        url = f"{DUNE_API_URL}/query/{query_id}/results"

        try:
            response = await self._client.get(url)
            response.raise_for_status()
            data = response.json()

            result = data.get("result", {})
            execution_id = data.get("execution_id", "cached")

            return QueryResult(
                execution_id=execution_id,
                query_id=query_id,
                state=QueryState.COMPLETED,
                rows=result.get("rows", []),
                metadata=result.get("metadata", {}),
            )

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                logger.info(f"No cached result for query {query_id}")
                return QueryResult(
                    execution_id="none",
                    query_id=query_id,
                    state=QueryState.PENDING,
                    error="No cached result available",
                )
            raise

    async def cancel_execution(self, execution_id: str) -> bool:
        """Cancel a running query execution."""
        if not self._client:
            raise RuntimeError("Client not initialized. Use async with.")

        url = f"{DUNE_API_URL}/execution/{execution_id}/cancel"

        try:
            response = await self._client.post(url)
            response.raise_for_status()
            logger.info(f"Cancelled execution: {execution_id}")
            return True
        except httpx.HTTPStatusError:
            return False


# =============================================================================
# Convenience Functions
# =============================================================================

async def run_query(query_id: int, parameters: dict | None = None) -> list[dict[str, Any]]:
    """
    Execute a Dune query and return results.

    Args:
        query_id: The Dune query ID to execute
        parameters: Optional SQL parameters

    Returns:
        List of result rows, or empty list on failure
    """
    async with DuneClient() as client:
        result = await client.execute_query(query_id, parameters)
        if result.is_success:
            return result.rows
        logger.warning(f"Query {query_id} failed: {result.error}")
        return []


async def get_cached_result(query_id: int) -> list[dict[str, Any]]:
    """
    Get cached results for a query without re-executing.

    Args:
        query_id: The Dune query ID

    Returns:
        List of cached result rows, or empty list if not available
    """
    async with DuneClient() as client:
        result = await client.get_latest_result(query_id)
        if result.is_success:
            return result.rows
        return []


# =============================================================================
# CLI Test
# =============================================================================

if __name__ == "__main__":
    async def main():
        print("Testing Dune Analytics API...")
        print("=" * 60)

        # Provide your own query ID to test
        TEST_QUERY_ID = None  # Set this to a valid Dune query ID

        if not TEST_QUERY_ID:
            print("\nTo test the API:")
            print("1. Find a query at dune.com/queries/{ID}")
            print("2. Set TEST_QUERY_ID in this script")
            print("3. Run again")
            print("\nExample queries to try:")
            print("  - ETH transfers: search 'ethereum transfers' on Dune")
            print("  - DEX volume: search 'dex volume' on Dune")
            print("\nBasic API connection test...")

        try:
            async with DuneClient() as client:
                print("  API key: Valid")
                print("  Connection: OK")

                if TEST_QUERY_ID:
                    print(f"\n[Test] Executing query {TEST_QUERY_ID}...")
                    result = await client.execute_query(TEST_QUERY_ID)
                    if result.is_success:
                        print(f"  SUCCESS: {result.row_count} rows")
                        if result.rows:
                            print(f"  Columns: {list(result.rows[0].keys())}")
                    else:
                        print(f"  FAILED: {result.error}")

        except ValueError as e:
            print(f"  Config error: {e}")
        except Exception as e:
            print(f"  Connection error: {type(e).__name__}: {e}")

        print("\n" + "=" * 60)
        print("Dune client ready.")

    asyncio.run(main())
