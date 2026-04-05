"""
RAG Bridge - Project Mechanism Information Retrieval

Connects infographic generation to the RAG system.
Retrieves detailed mechanism/system explanations for infographic content.
"""

import os
from typing import Optional, List, Dict, Any

# Import from sibling RAG module
try:
    from ..rag import ProjectDocs, search_docs, get_doc_context
    HAS_RAG = True
except ImportError:
    HAS_RAG = False

try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False


class RAGBridge:
    """
    Bridge between RAG system and infographic generation.

    Retrieves mechanism/system information from project documentation
    that can be used to build infographic content.
    """

    # Query templates for different infographic types
    MECHANISM_QUERY_TEMPLATES = {
        "horizontal_flow": "How does {topic} work in {project}? Explain the architecture and flow step by step.",
        "funnel": "What are the stages or levels of {topic} in {project}? Show the narrowing/filtering process.",
        "comparison": "Compare {topic} in {project} with traditional approaches. What are the differences?",
        "cycle": "Explain the cyclical process of {topic} in {project}. What phases repeat?",
        "timeline": "What is the history or roadmap of {topic} in {project}?",
        "pyramid": "What are the layers or hierarchy of {topic} in {project}?",
        "hub_spoke": "What components connect to {topic} in {project}? Show the ecosystem.",
        "steps": "How to use or implement {topic} in {project}? Step by step guide.",
        "stats": "What are the key metrics and statistics for {topic} in {project}?",
        "pros_cons": "What are the advantages and disadvantages of {topic} in {project}?",
    }

    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "smm_project_docs",
        api_key: Optional[str] = None
    ):
        """
        Initialize RAG Bridge.

        Args:
            qdrant_url: Qdrant server URL
            collection_name: Collection name for docs
            api_key: Google AI API key (for query expansion)
        """
        if not HAS_RAG:
            raise ImportError("RAG module not available. Check src.rag package.")

        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY")

        # Lazy-loaded components
        self._docs: Optional[ProjectDocs] = None
        self._llm = None

    @property
    def docs(self) -> "ProjectDocs":
        """Lazy-load ProjectDocs."""
        if self._docs is None:
            self._docs = ProjectDocs(
                qdrant_url=self.qdrant_url,
                collection_name=self.collection_name
            )
        return self._docs

    @property
    def llm(self):
        """Lazy-load LLM for query expansion."""
        if self._llm is None and HAS_GENAI and self.api_key:
            genai.configure(api_key=self.api_key)
            self._llm = genai.GenerativeModel("gemini-2.0-flash")
        return self._llm

    def get_mechanism_context(
        self,
        project: str,
        topic: str,
        template_name: Optional[str] = None,
        max_tokens: int = 3000,
        limit: int = 10,
        use_enhanced: bool = True
    ) -> str:
        """
        Get mechanism/system information for infographic generation.

        This retrieves detailed technical information about how a mechanism
        works in a project - suitable for building infographic content.

        Args:
            project: Project name (e.g., "eigenlayer", "uniswap")
            topic: Topic/mechanism to explain (e.g., "restaking", "flash loans")
            template_name: Optional template name to customize query
            max_tokens: Max tokens to retrieve
            limit: Max chunks to retrieve
            use_enhanced: Use hybrid search + reranking

        Returns:
            Retrieved context as a single string
        """
        # Build query based on template
        if template_name and template_name in self.MECHANISM_QUERY_TEMPLATES:
            query = self.MECHANISM_QUERY_TEMPLATES[template_name].format(
                topic=topic,
                project=project
            )
        else:
            # Default query
            query = f"How does {topic} work in {project}? Explain the mechanism, architecture, and key components."

        # Search with enhanced pipeline
        if use_enhanced:
            try:
                results = self.docs.search_enhanced(
                    query=query,
                    project=project,
                    limit=limit,
                    use_hybrid=True,
                    use_rerank=True,
                    candidates=limit * 2
                )
            except Exception:
                # Fallback to basic search
                results = self.docs.search(
                    query=query,
                    project=project,
                    limit=limit
                )
        else:
            results = self.docs.search(
                query=query,
                project=project,
                limit=limit
            )

        if not results:
            return ""

        # Build context string
        context_parts = []
        total_chars = 0
        max_chars = max_tokens * 4  # Rough estimate

        for r in results:
            chunk_text = f"# {r.get('title', 'Documentation')}\n\n{r['text']}\n"

            if total_chars + len(chunk_text) > max_chars:
                # Add truncated
                remaining = max_chars - total_chars - 50
                if remaining > 100:
                    context_parts.append(chunk_text[:remaining] + "...")
                break

            context_parts.append(chunk_text)
            total_chars += len(chunk_text)

        return "\n---\n".join(context_parts)

    async def get_mechanism_context_expanded(
        self,
        project: str,
        topic: str,
        template_name: Optional[str] = None,
        max_tokens: int = 3000,
        limit: int = 10
    ) -> str:
        """
        Get mechanism context with query expansion.

        Uses LLM to generate multiple query variations for better recall.

        Args:
            project: Project name
            topic: Topic/mechanism
            template_name: Optional template name
            max_tokens: Max tokens
            limit: Max chunks per query

        Returns:
            Combined context from multiple queries
        """
        if not self.llm:
            # Fallback to basic
            return self.get_mechanism_context(
                project=project,
                topic=topic,
                template_name=template_name,
                max_tokens=max_tokens,
                limit=limit
            )

        # Generate query variations
        expansion_prompt = f"""Generate 3 different search queries to find documentation about "{topic}" in {project}.
Each query should focus on a different aspect:
1. Technical mechanism/architecture
2. Key components and relationships
3. Use cases and examples

Return ONLY the 3 queries, one per line, no numbering."""

        try:
            response = self.llm.generate_content(expansion_prompt)
            queries = [q.strip() for q in response.text.strip().split("\n") if q.strip()][:3]
        except Exception:
            queries = [f"How does {topic} work in {project}?"]

        # Search with each query
        all_results: Dict[str, dict] = {}  # url -> result (dedup)

        for query in queries:
            try:
                results = self.docs.search_enhanced(
                    query=query,
                    project=project,
                    limit=limit // len(queries) + 1,
                    use_hybrid=True,
                    use_rerank=True
                )
                for r in results:
                    url = r.get("url", "")
                    if url not in all_results:
                        all_results[url] = r
            except Exception:
                continue

        if not all_results:
            return ""

        # Sort by score and build context
        results = sorted(
            all_results.values(),
            key=lambda x: x.get("score", 0) + x.get("rerank_score", 0),
            reverse=True
        )

        context_parts = []
        total_chars = 0
        max_chars = max_tokens * 4

        for r in results:
            chunk_text = f"# {r.get('title', 'Documentation')}\n\n{r['text']}\n"

            if total_chars + len(chunk_text) > max_chars:
                break

            context_parts.append(chunk_text)
            total_chars += len(chunk_text)

        return "\n---\n".join(context_parts)

    def list_available_projects(self) -> List[str]:
        """List all projects with indexed documentation."""
        return self.docs.list_projects()

    def search_raw(
        self,
        query: str,
        project: Optional[str] = None,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Raw search for debugging/exploration.

        Returns the raw search results.
        """
        return self.docs.search_enhanced(
            query=query,
            project=project,
            limit=limit,
            use_hybrid=True,
            use_rerank=True
        )


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def get_infographic_context(
    project: str,
    topic: str,
    template_name: Optional[str] = None,
    max_tokens: int = 3000
) -> str:
    """
    Quick function to get RAG context for infographic generation.

    Args:
        project: Project name (e.g., "eigenlayer")
        topic: Topic/mechanism (e.g., "restaking")
        template_name: Optional template to customize query
        max_tokens: Max tokens to retrieve

    Returns:
        Context string
    """
    bridge = RAGBridge()
    return bridge.get_mechanism_context(
        project=project,
        topic=topic,
        template_name=template_name,
        max_tokens=max_tokens
    )


async def get_infographic_context_expanded(
    project: str,
    topic: str,
    template_name: Optional[str] = None,
    max_tokens: int = 3000
) -> str:
    """
    Quick function to get RAG context with query expansion.

    Args:
        project: Project name
        topic: Topic/mechanism
        template_name: Optional template
        max_tokens: Max tokens

    Returns:
        Context string
    """
    bridge = RAGBridge()
    return await bridge.get_mechanism_context_expanded(
        project=project,
        topic=topic,
        template_name=template_name,
        max_tokens=max_tokens
    )


# =============================================================================
# TOPIC SUGGESTIONS
# =============================================================================

# Common mechanism topics per project category
PROJECT_TOPIC_SUGGESTIONS = {
    # DeFi Protocols
    "aave": [
        "flash loans",
        "liquidation mechanism",
        "interest rate model",
        "health factor",
        "governance",
    ],
    "uniswap": [
        "automated market maker",
        "liquidity pools",
        "concentrated liquidity",
        "swap routing",
        "v4 hooks",
    ],
    "compound": [
        "cTokens",
        "interest rate model",
        "liquidation",
        "governance",
    ],

    # L2/Rollups
    "arbitrum": [
        "fraud proofs",
        "sequencer",
        "nitro architecture",
        "stylus",
        "orbit chains",
    ],
    "optimism": [
        "fault proofs",
        "op stack",
        "superchain",
        "bedrock",
    ],
    "zksync": [
        "zkrollup",
        "zkevm",
        "account abstraction",
        "hyperchains",
    ],

    # Restaking/Security
    "eigenlayer": [
        "restaking",
        "actively validated services",
        "operator registration",
        "slashing",
        "delegation",
    ],

    # Stablecoins
    "makerdao": [
        "cdp mechanism",
        "stability fee",
        "liquidation",
        "dai savings rate",
    ],

    # General
    "default": [
        "architecture",
        "tokenomics",
        "governance",
        "security model",
        "user flow",
    ],
}


def suggest_topics(project: str) -> List[str]:
    """
    Get suggested infographic topics for a project.

    Args:
        project: Project name

    Returns:
        List of suggested topics
    """
    project_lower = project.lower()
    return PROJECT_TOPIC_SUGGESTIONS.get(
        project_lower,
        PROJECT_TOPIC_SUGGESTIONS["default"]
    )
