"""
Cross-Encoder Reranker for RAG Quality Improvement

Uses cross-encoder models to rerank initial retrieval results.
Cross-encoders process query-document pairs jointly, providing
more accurate relevance scores than bi-encoder similarity.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class Reranker:
    """
    Cross-encoder based reranker for improving retrieval quality.

    Cross-encoders are more accurate than bi-encoders because they:
    - Process query and document together (bidirectional attention)
    - Can capture fine-grained semantic relationships
    - Better at distinguishing subtle relevance differences

    Trade-off: Slower than bi-encoders (can't pre-compute embeddings)

    Usage:
        reranker = Reranker()
        results = indexer.search("query", limit=20)  # Get more candidates
        reranked = reranker.rerank("query", results, top_k=5)
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: Optional[str] = None,
    ):
        """
        Initialize reranker with cross-encoder model.

        Args:
            model_name: Cross-encoder model to use. Options:
                - "BAAI/bge-reranker-v2-m3" (multilingual, fast, recommended)
                - "BAAI/bge-reranker-large" (best quality, slower)
                - "cross-encoder/ms-marco-MiniLM-L-6-v2" (English only, very fast)
            device: Device to use ("cuda", "cpu", or None for auto)
        """
        self.model_name = model_name
        self.device = device
        self._model = None

    @property
    def model(self):
        """Lazy-load model on first use."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info(f"Loading cross-encoder model: {self.model_name}")
            self._model = CrossEncoder(self.model_name, device=self.device)
            logger.info("Cross-encoder model loaded")
        return self._model

    def rerank(
        self,
        query: str,
        results: list[dict],
        top_k: int = 5,
        return_scores: bool = True,
    ) -> list[dict]:
        """
        Rerank search results using cross-encoder.

        Args:
            query: The search query
            results: List of search results with "text" field
            top_k: Number of top results to return
            return_scores: Whether to add rerank_score to results

        Returns:
            Reranked results (top_k items, sorted by rerank score)
        """
        if not results:
            return []

        if len(results) <= 1:
            return results[:top_k]

        # Create query-document pairs
        pairs = [(query, r["text"]) for r in results]

        # Get cross-encoder scores
        scores = self.model.predict(pairs, show_progress_bar=False)

        # Attach scores to results
        scored_results = []
        for i, r in enumerate(results):
            result_copy = r.copy()
            if return_scores:
                result_copy["rerank_score"] = float(scores[i])
            result_copy["_sort_score"] = float(scores[i])
            scored_results.append(result_copy)

        # Sort by rerank score (descending)
        scored_results.sort(key=lambda x: x["_sort_score"], reverse=True)

        # Remove internal sort key and return top_k
        for r in scored_results:
            del r["_sort_score"]

        return scored_results[:top_k]

    def rerank_with_threshold(
        self,
        query: str,
        results: list[dict],
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[dict]:
        """
        Rerank and filter by minimum rerank score.

        Args:
            query: The search query
            results: List of search results
            top_k: Max number of results to return
            min_score: Minimum rerank score threshold

        Returns:
            Filtered and reranked results
        """
        reranked = self.rerank(query, results, top_k=len(results), return_scores=True)

        # Filter by threshold
        filtered = [r for r in reranked if r.get("rerank_score", 0) >= min_score]

        return filtered[:top_k]


class CachedReranker(Reranker):
    """
    Reranker with LRU caching for repeated queries.

    Useful when the same query might be reranked multiple times
    (e.g., pagination, A/B testing).
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        cache_size: int = 100,
        device: Optional[str] = None,
    ):
        super().__init__(model_name, device)
        self.cache_size = cache_size
        self._cache: dict[str, float] = {}
        self._cache_order: list[str] = []

    def _cache_key(self, query: str, text: str) -> str:
        """Generate cache key for query-doc pair."""
        return f"{hash(query)}:{hash(text)}"

    def _get_cached_score(self, query: str, text: str) -> Optional[float]:
        """Get cached score if available."""
        key = self._cache_key(query, text)
        return self._cache.get(key)

    def _set_cached_score(self, query: str, text: str, score: float):
        """Cache a score, evicting old entries if needed."""
        key = self._cache_key(query, text)
        if key not in self._cache:
            if len(self._cache_order) >= self.cache_size:
                # Evict oldest
                old_key = self._cache_order.pop(0)
                del self._cache[old_key]
            self._cache_order.append(key)
        self._cache[key] = score

    def rerank(
        self,
        query: str,
        results: list[dict],
        top_k: int = 5,
        return_scores: bool = True,
    ) -> list[dict]:
        """Rerank with caching."""
        if not results:
            return []

        # Check cache and collect uncached pairs
        uncached_indices = []
        cached_scores = {}

        for i, r in enumerate(results):
            cached = self._get_cached_score(query, r["text"])
            if cached is not None:
                cached_scores[i] = cached
            else:
                uncached_indices.append(i)

        # Score uncached pairs
        if uncached_indices:
            pairs = [(query, results[i]["text"]) for i in uncached_indices]
            scores = self.model.predict(pairs, show_progress_bar=False)

            for idx, score in zip(uncached_indices, scores):
                cached_scores[idx] = float(score)
                self._set_cached_score(query, results[idx]["text"], float(score))

        # Build scored results
        scored_results = []
        for i, r in enumerate(results):
            result_copy = r.copy()
            score = cached_scores[i]
            if return_scores:
                result_copy["rerank_score"] = score
            result_copy["_sort_score"] = score
            scored_results.append(result_copy)

        # Sort and return
        scored_results.sort(key=lambda x: x["_sort_score"], reverse=True)
        for r in scored_results:
            del r["_sort_score"]

        return scored_results[:top_k]
