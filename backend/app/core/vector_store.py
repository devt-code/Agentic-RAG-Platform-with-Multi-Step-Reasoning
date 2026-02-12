"""PostgreSQL + pgvector based vector store with advanced retrieval capabilities."""

from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from loguru import logger
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.embeddings import EmbeddingManager
from app.models.database import DocumentChunk


class VectorStore:
    """Vector store using pgvector for similarity search with hybrid retrieval."""

    def __init__(self, embedding_manager: Optional[EmbeddingManager] = None):
        self.embedding_manager = embedding_manager or EmbeddingManager()

    async def add_chunks(
        self,
        db: AsyncSession,
        chunks: List[Dict[str, Any]],
    ) -> List[UUID]:
        """Add document chunks with embeddings to the vector store."""
        texts = [chunk["content"] for chunk in chunks]
        embeddings = await self.embedding_manager.embed_texts(texts)

        chunk_ids = []
        for chunk_data, embedding in zip(chunks, embeddings):
            db_chunk = DocumentChunk(
                document_id=chunk_data["document_id"],
                content=chunk_data["content"],
                chunk_index=chunk_data["chunk_index"],
                embedding=embedding,
                metadata_=chunk_data.get("metadata", {}),
            )
            db.add(db_chunk)
            await db.flush()
            chunk_ids.append(db_chunk.id)

        logger.info(f"Added {len(chunk_ids)} chunks to vector store")
        return chunk_ids

    async def similarity_search(
        self,
        db: AsyncSession,
        query: str,
        k: int = 5,
        score_threshold: float = 0.0,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Perform cosine similarity search using pgvector."""
        query_embedding = await self.embedding_manager.embed_query(query)

        # Build the query with cosine distance
        sql = text("""
            SELECT
                dc.*,
                1 - (dc.embedding <=> :query_embedding::vector) as similarity_score
            FROM document_chunks dc
            WHERE 1=1
            {filter_clause}
            ORDER BY dc.embedding <=> :query_embedding::vector
            LIMIT :k
        """.format(
            filter_clause=self._build_filter_clause(filter_metadata) if filter_metadata else ""
        ))

        params = {"query_embedding": str(query_embedding), "k": k}

        result = await db.execute(sql, params)
        rows = result.fetchall()

        results = []
        for row in rows:
            score = float(row.similarity_score)
            if score >= score_threshold:
                chunk = DocumentChunk(
                    id=row.id,
                    document_id=row.document_id,
                    content=row.content,
                    chunk_index=row.chunk_index,
                    metadata_=row.metadata if hasattr(row, 'metadata') else {},
                )
                results.append((chunk, score))

        return results

    async def hybrid_search(
        self,
        db: AsyncSession,
        query: str,
        k: int = 5,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Hybrid search combining semantic similarity and full-text keyword search."""
        query_embedding = await self.embedding_manager.embed_query(query)

        sql = text("""
            WITH semantic AS (
                SELECT
                    id,
                    document_id,
                    content,
                    chunk_index,
                    metadata,
                    1 - (embedding <=> :query_embedding::vector) as semantic_score
                FROM document_chunks
                ORDER BY embedding <=> :query_embedding::vector
                LIMIT :k * 3
            ),
            keyword AS (
                SELECT
                    id,
                    ts_rank_cd(to_tsvector('english', content), plainto_tsquery('english', :query)) as keyword_score
                FROM document_chunks
                WHERE to_tsvector('english', content) @@ plainto_tsquery('english', :query)
                LIMIT :k * 3
            )
            SELECT
                s.id,
                s.document_id,
                s.content,
                s.chunk_index,
                s.metadata,
                (COALESCE(s.semantic_score, 0) * :semantic_weight +
                 COALESCE(k.keyword_score, 0) * :keyword_weight) as combined_score
            FROM semantic s
            LEFT JOIN keyword k ON s.id = k.id
            ORDER BY combined_score DESC
            LIMIT :k
        """)

        params = {
            "query_embedding": str(query_embedding),
            "query": query,
            "k": k,
            "semantic_weight": semantic_weight,
            "keyword_weight": keyword_weight,
        }

        result = await db.execute(sql, params)
        rows = result.fetchall()

        results = []
        for row in rows:
            chunk = DocumentChunk(
                id=row.id,
                document_id=row.document_id,
                content=row.content,
                chunk_index=row.chunk_index,
                metadata_=row.metadata if hasattr(row, 'metadata') else {},
            )
            results.append((chunk, float(row.combined_score)))

        return results

    async def mmr_search(
        self,
        db: AsyncSession,
        query: str,
        k: int = 5,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Maximal Marginal Relevance search for diverse results."""
        query_embedding = await self.embedding_manager.embed_query(query)

        # First fetch more candidates
        candidates = await self.similarity_search(db, query, k=fetch_k)
        if not candidates:
            return []

        # Apply MMR
        selected = []
        candidate_list = list(candidates)

        import numpy as np

        query_emb = np.array(query_embedding)

        while len(selected) < k and candidate_list:
            best_score = -float("inf")
            best_idx = 0

            for i, (chunk, sim_score) in enumerate(candidate_list):
                # Relevance to query
                relevance = sim_score

                # Max similarity to already selected
                max_sim = 0.0
                if selected:
                    for sel_chunk, _ in selected:
                        if hasattr(sel_chunk, '_embedding') and hasattr(chunk, '_embedding'):
                            sim = self.embedding_manager.cosine_similarity(
                                sel_chunk._embedding, chunk._embedding
                            )
                            max_sim = max(max_sim, sim)

                # MMR score
                mmr_score = lambda_mult * relevance - (1 - lambda_mult) * max_sim
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

            selected.append(candidate_list.pop(best_idx))

        return selected

    async def delete_by_document(self, db: AsyncSession, document_id: UUID) -> int:
        """Delete all chunks for a document."""
        result = await db.execute(
            text("DELETE FROM document_chunks WHERE document_id = :doc_id"),
            {"doc_id": str(document_id)},
        )
        count = result.rowcount
        logger.info(f"Deleted {count} chunks for document {document_id}")
        return count

    def _build_filter_clause(self, filter_metadata: Dict[str, Any]) -> str:
        """Build SQL WHERE clause for metadata filtering."""
        clauses = []
        for key, value in filter_metadata.items():
            clauses.append(f"AND dc.metadata->>'{key}' = '{value}'")
        return " ".join(clauses)
