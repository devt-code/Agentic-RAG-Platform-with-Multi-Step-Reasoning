"""Advanced retriever with multi-strategy search, query expansion, and reranking."""

from typing import Any, Dict, List, Optional, Tuple

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.embeddings import EmbeddingManager
from app.core.llm import LLMManager
from app.core.vector_store import VectorStore
from app.models.database import DocumentChunk
from app.rag.reranker import Reranker


class AdvancedRetriever:
    """
    Multi-strategy retriever that combines:
    - Semantic similarity search
    - Hybrid search (semantic + keyword)
    - MMR for diversity
    - Query expansion for better recall
    - Cross-encoder reranking for precision
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        llm_manager: Optional[LLMManager] = None,
        embedding_manager: Optional[EmbeddingManager] = None,
    ):
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.vector_store = vector_store or VectorStore(self.embedding_manager)
        self.llm = llm_manager or LLMManager()
        self.reranker = Reranker(self.llm)

    async def retrieve(
        self,
        db: AsyncSession,
        query: str,
        k: int = 5,
        strategy: str = "hybrid",
        use_query_expansion: bool = True,
        use_reranking: bool = True,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        Retrieve relevant document chunks using the specified strategy.

        Strategies:
        - "semantic": Pure cosine similarity
        - "hybrid": Semantic + keyword search
        - "mmr": Maximal Marginal Relevance for diversity
        - "multi": Combine all strategies with reciprocal rank fusion
        """
        queries = [query]

        # Query expansion: generate related queries for better recall
        if use_query_expansion:
            expanded = await self._expand_query(query)
            queries.extend(expanded)
            logger.info(f"Expanded to {len(queries)} queries")

        all_results = {}

        for q in queries:
            if strategy == "semantic":
                results = await self.vector_store.similarity_search(
                    db, q, k=k * 2, filter_metadata=filter_metadata
                )
            elif strategy == "hybrid":
                results = await self.vector_store.hybrid_search(db, q, k=k * 2)
            elif strategy == "mmr":
                results = await self.vector_store.mmr_search(db, q, k=k * 2)
            elif strategy == "multi":
                results = await self._multi_strategy_search(db, q, k=k * 2, filter_metadata=filter_metadata)
            else:
                results = await self.vector_store.similarity_search(
                    db, q, k=k * 2, filter_metadata=filter_metadata
                )

            # Deduplicate by chunk ID
            for chunk, score in results:
                chunk_id = str(chunk.id)
                if chunk_id not in all_results or all_results[chunk_id][1] < score:
                    all_results[chunk_id] = (chunk, score)

        # Sort by score
        sorted_results = sorted(all_results.values(), key=lambda x: x[1], reverse=True)

        # Rerank with cross-encoder for precision
        if use_reranking and sorted_results:
            sorted_results = await self.reranker.rerank(query, sorted_results, k=k)
        else:
            sorted_results = sorted_results[:k]

        logger.info(f"Retrieved {len(sorted_results)} chunks for query: {query[:100]}...")
        return sorted_results

    async def _expand_query(self, query: str) -> List[str]:
        """Generate expanded queries for better recall."""
        prompt = f"""Generate 2 alternative search queries for the following question.
The queries should capture different aspects or phrasings of the original question.
Return ONLY the queries, one per line, without numbering or explanation.

Original question: {query}"""

        try:
            result = await self.llm.generate(prompt)
            expanded = [q.strip() for q in result.strip().split("\n") if q.strip()]
            return expanded[:2]
        except Exception as e:
            logger.warning(f"Query expansion failed: {e}")
            return []

    async def _multi_strategy_search(
        self,
        db: AsyncSession,
        query: str,
        k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Combine multiple search strategies using Reciprocal Rank Fusion."""
        # Run all strategies
        semantic_results = await self.vector_store.similarity_search(
            db, query, k=k, filter_metadata=filter_metadata
        )
        hybrid_results = await self.vector_store.hybrid_search(db, query, k=k)
        mmr_results = await self.vector_store.mmr_search(db, query, k=k)

        # Reciprocal Rank Fusion
        rrf_scores = {}
        rrf_constant = 60  # Standard RRF constant

        for rank, (chunk, _) in enumerate(semantic_results):
            chunk_id = str(chunk.id)
            rrf_scores.setdefault(chunk_id, {"chunk": chunk, "score": 0.0})
            rrf_scores[chunk_id]["score"] += 1.0 / (rrf_constant + rank + 1)

        for rank, (chunk, _) in enumerate(hybrid_results):
            chunk_id = str(chunk.id)
            rrf_scores.setdefault(chunk_id, {"chunk": chunk, "score": 0.0})
            rrf_scores[chunk_id]["score"] += 1.0 / (rrf_constant + rank + 1)

        for rank, (chunk, _) in enumerate(mmr_results):
            chunk_id = str(chunk.id)
            rrf_scores.setdefault(chunk_id, {"chunk": chunk, "score": 0.0})
            rrf_scores[chunk_id]["score"] += 1.0 / (rrf_constant + rank + 1)

        # Sort by RRF score
        fused = [(v["chunk"], v["score"]) for v in rrf_scores.values()]
        fused.sort(key=lambda x: x[1], reverse=True)

        return fused[:k]
