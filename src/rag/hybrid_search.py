"""
Hybrid Search: BM25 + Dense Vector with RRF Fusion

Combines lexical (BM25) and semantic (dense vector) search for better retrieval:
- BM25: Exact keyword matching, good for specific terms (API names, functions)
- Dense: Semantic similarity, good for conceptual queries
- RRF: Reciprocal Rank Fusion to merge results

Requires: pip install rank-bm25
"""

import logging
from typing import Optional
import hashlib

logger = logging.getLogger(__name__)


class HybridSearcher:
    """
    Hybrid search combining BM25 and dense vector retrieval.

    BM25 catches exact keyword matches that pure semantic search might miss.
    RRF (Reciprocal Rank Fusion) merges results from both methods.

    Usage:
        from src.rag.hybrid_search import HybridSearcher
        from src.rag.robust_scraper import DocIndexer

        indexer = DocIndexer()
        hybrid = HybridSearcher(indexer)
        hybrid.build_bm25_index("eigenlayer")  # Build once per project

        results = hybrid.search("AVS operator registration", project="eigenlayer")
    """

    def __init__(
        self,
        indexer,  # DocIndexer instance
        alpha: float = 0.7,
        rrf_k: int = 60,
    ):
        """
        Initialize hybrid searcher.

        Args:
            indexer: DocIndexer instance for dense search
            alpha: Weight for dense search (1-alpha = BM25 weight)
                   Default 0.7 = 70% dense, 30% BM25
            rrf_k: RRF constant (higher = more weight to top ranks)
        """
        self.indexer = indexer
        self.alpha = alpha
        self.rrf_k = rrf_k

        # BM25 index state (per-project)
        self._bm25_indexes: dict = {}  # project -> BM25Okapi
        self._corpus_data: dict = {}  # project -> list of (id, metadata)

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace tokenization with lowercasing."""
        import re

        # Remove punctuation, lowercase, split
        text = re.sub(r"[^\w\s]", " ", text.lower())
        tokens = text.split()
        # Filter very short tokens
        return [t for t in tokens if len(t) > 1]

    def _generate_doc_id(self, url: str, chunk_index: int = 0) -> str:
        """Generate unique document ID."""
        content = f"{url}:{chunk_index}"
        return hashlib.md5(content.encode()).hexdigest()

    def build_bm25_index(self, project: Optional[str] = None):
        """
        Build BM25 index from Qdrant chunks.

        Args:
            project: Filter by project (None = all projects)
        """
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            logger.error("rank-bm25 not installed. Run: pip install rank-bm25")
            raise

        logger.info(f"Building BM25 index for project: {project or 'all'}")

        # Get all chunks from Qdrant
        chunks = self._get_all_chunks(project)

        if not chunks:
            logger.warning("No chunks found for BM25 index")
            return

        # Build corpus
        corpus = []
        corpus_data = []

        for chunk in chunks:
            tokens = self._tokenize(chunk["text"])
            doc_id = self._generate_doc_id(
                chunk["url"], chunk.get("chunk_index", 0)
            )
            corpus.append(tokens)
            corpus_data.append(
                {
                    "id": doc_id,
                    "text": chunk["text"],
                    "url": chunk["url"],
                    "title": chunk["title"],
                    "project": chunk["project"],
                }
            )

        # Create BM25 index
        bm25 = BM25Okapi(corpus)

        # Store by project key
        cache_key = project or "__all__"
        self._bm25_indexes[cache_key] = bm25
        self._corpus_data[cache_key] = corpus_data

        logger.info(f"BM25 index built with {len(corpus)} documents")

    def _get_all_chunks(self, project: Optional[str] = None) -> list[dict]:
        """Scroll through all chunks in Qdrant."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        chunks = []
        offset = None

        filter_conditions = None
        if project:
            filter_conditions = Filter(
                must=[FieldCondition(key="project", match=MatchValue(value=project))]
            )

        while True:
            results = self.indexer.qdrant.scroll(
                collection_name=self.indexer.collection_name,
                limit=100,
                offset=offset,
                scroll_filter=filter_conditions,
                with_payload=True,
                with_vectors=False,
            )

            points, offset = results

            for point in points:
                chunks.append(
                    {
                        "id": point.id,
                        "text": point.payload.get("text", ""),
                        "url": point.payload.get("url", ""),
                        "title": point.payload.get("title", ""),
                        "project": point.payload.get("project", ""),
                        "chunk_index": point.payload.get("chunk_index", 0),
                    }
                )

            if offset is None:
                break

        return chunks

    def _bm25_search(
        self, query: str, project: Optional[str] = None, limit: int = 10
    ) -> list[dict]:
        """Search using BM25."""
        import numpy as np

        cache_key = project or "__all__"

        # Build index if not exists
        if cache_key not in self._bm25_indexes:
            self.build_bm25_index(project)

        if cache_key not in self._bm25_indexes:
            return []

        bm25 = self._bm25_indexes[cache_key]
        corpus_data = self._corpus_data[cache_key]

        # Tokenize query
        query_tokens = self._tokenize(query)

        # Get BM25 scores
        scores = bm25.get_scores(query_tokens)

        # Get top results
        top_indices = np.argsort(scores)[-limit:][::-1]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                result = corpus_data[idx].copy()
                result["bm25_score"] = float(scores[idx])
                results.append(result)

        return results

    def _rrf_fusion(
        self,
        dense_results: list[dict],
        bm25_results: list[dict],
        limit: int,
    ) -> list[dict]:
        """
        Reciprocal Rank Fusion to merge dense and BM25 results.

        RRF score = sum(1 / (k + rank))

        This gives more weight to documents that appear in both result sets
        and rank highly in each.
        """
        scores: dict[str, float] = {}
        metadata: dict[str, dict] = {}

        # Process dense results
        for rank, r in enumerate(dense_results):
            doc_id = r.get("id") or self._generate_doc_id(
                r["url"], r.get("chunk_index", 0)
            )
            rrf_score = self.alpha / (self.rrf_k + rank + 1)
            scores[doc_id] = scores.get(doc_id, 0) + rrf_score

            if doc_id not in metadata:
                metadata[doc_id] = {
                    "text": r["text"],
                    "url": r["url"],
                    "title": r["title"],
                    "project": r["project"],
                    "dense_score": r.get("score", 0),
                    "dense_rank": rank + 1,
                }
            else:
                metadata[doc_id]["dense_score"] = r.get("score", 0)
                metadata[doc_id]["dense_rank"] = rank + 1

        # Process BM25 results
        for rank, r in enumerate(bm25_results):
            doc_id = r.get("id") or self._generate_doc_id(
                r["url"], r.get("chunk_index", 0)
            )
            rrf_score = (1 - self.alpha) / (self.rrf_k + rank + 1)
            scores[doc_id] = scores.get(doc_id, 0) + rrf_score

            if doc_id not in metadata:
                metadata[doc_id] = {
                    "text": r["text"],
                    "url": r["url"],
                    "title": r["title"],
                    "project": r["project"],
                    "bm25_score": r.get("bm25_score", 0),
                    "bm25_rank": rank + 1,
                }
            else:
                metadata[doc_id]["bm25_score"] = r.get("bm25_score", 0)
                metadata[doc_id]["bm25_rank"] = rank + 1

        # Sort by RRF score
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        # Build final results
        results = []
        for doc_id in sorted_ids[:limit]:
            result = metadata[doc_id].copy()
            result["score"] = scores[doc_id]  # RRF score
            result["id"] = doc_id
            results.append(result)

        return results

    def search(
        self,
        query: str,
        project: Optional[str] = None,
        limit: int = 10,
        dense_candidates: int = 20,
        bm25_candidates: int = 20,
    ) -> list[dict]:
        """
        Hybrid search with RRF fusion.

        Args:
            query: Search query
            project: Filter by project
            limit: Number of final results
            dense_candidates: Candidates from dense search
            bm25_candidates: Candidates from BM25 search

        Returns:
            Merged and ranked results
        """
        # Get dense results
        dense_results = self.indexer.search(
            query, project=project, limit=dense_candidates
        )

        # Get BM25 results
        bm25_results = self._bm25_search(query, project=project, limit=bm25_candidates)

        # Fuse with RRF
        fused = self._rrf_fusion(dense_results, bm25_results, limit)

        logger.debug(
            f"Hybrid search: {len(dense_results)} dense + {len(bm25_results)} BM25 -> {len(fused)} fused"
        )

        return fused

    def clear_cache(self, project: Optional[str] = None):
        """Clear BM25 index cache."""
        if project:
            cache_key = project
            if cache_key in self._bm25_indexes:
                del self._bm25_indexes[cache_key]
                del self._corpus_data[cache_key]
        else:
            self._bm25_indexes.clear()
            self._corpus_data.clear()
