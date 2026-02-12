"""Knowledge graph management for relationship-aware retrieval."""

from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

import networkx as nx
from loguru import logger
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.embeddings import EmbeddingManager
from app.graph_rag.entity_extractor import EntityExtractor, ExtractionResult
from app.models.database import KGEntity, KGRelation


class KnowledgeGraphManager:
    """
    Manages the knowledge graph stored in PostgreSQL.
    
    Provides:
    - Entity and relation CRUD operations
    - Graph construction from documents
    - Subgraph extraction
    - Graph traversal and querying
    - NetworkX integration for graph algorithms
    """

    def __init__(
        self,
        embedding_manager: Optional[EmbeddingManager] = None,
        entity_extractor: Optional[EntityExtractor] = None,
    ):
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.extractor = entity_extractor or EntityExtractor()

    async def build_from_chunks(
        self,
        db: AsyncSession,
        chunks: List[str],
        document_id: Optional[UUID] = None,
    ) -> Dict[str, Any]:
        """Build knowledge graph from document chunks."""
        # Extract entities and relations
        extraction = await self.extractor.extract_from_chunks(chunks)

        # Store entities
        entity_map = {}
        for entity in extraction.entities:
            db_entity = await self._upsert_entity(db, entity, document_id)
            entity_map[entity.name.lower()] = db_entity.id

        # Store relations
        relations_created = 0
        for relation in extraction.relations:
            source_id = entity_map.get(relation.source.lower())
            target_id = entity_map.get(relation.target.lower())

            if source_id and target_id:
                await self._create_relation(
                    db, source_id, target_id,
                    relation.relation_type, relation.confidence,
                    relation.properties,
                )
                relations_created += 1

        await db.commit()

        logger.info(
            f"Built graph: {len(entity_map)} entities, {relations_created} relations"
        )

        return {
            "entities_created": len(entity_map),
            "relations_created": relations_created,
        }

    async def _upsert_entity(
        self,
        db: AsyncSession,
        entity,
        document_id: Optional[UUID] = None,
    ) -> KGEntity:
        """Create or update an entity."""
        # Check if entity exists
        result = await db.execute(
            select(KGEntity).where(
                KGEntity.name == entity.name,
                KGEntity.entity_type == entity.entity_type,
            )
        )
        existing = result.scalar_one_or_none()

        if existing:
            # Update properties
            if entity.description and not existing.description:
                existing.description = entity.description
            if entity.properties:
                props = existing.properties or {}
                props.update(entity.properties)
                existing.properties = props
            return existing

        # Create new entity with embedding
        embedding = await self.embedding_manager.embed_query(
            f"{entity.name}: {entity.description or entity.entity_type}"
        )

        db_entity = KGEntity(
            name=entity.name,
            entity_type=entity.entity_type,
            description=entity.description,
            properties={
                **(entity.properties or {}),
                "document_id": str(document_id) if document_id else None,
            },
            embedding=embedding,
        )
        db.add(db_entity)
        await db.flush()
        return db_entity

    async def _create_relation(
        self,
        db: AsyncSession,
        source_id: UUID,
        target_id: UUID,
        relation_type: str,
        confidence: float = 1.0,
        properties: Optional[Dict[str, Any]] = None,
    ) -> KGRelation:
        """Create a relation between entities."""
        # Check for existing relation
        result = await db.execute(
            select(KGRelation).where(
                KGRelation.source_entity_id == source_id,
                KGRelation.target_entity_id == target_id,
                KGRelation.relation_type == relation_type,
            )
        )
        existing = result.scalar_one_or_none()

        if existing:
            existing.confidence = max(existing.confidence, confidence)
            return existing

        relation = KGRelation(
            source_entity_id=source_id,
            target_entity_id=target_id,
            relation_type=relation_type,
            confidence=confidence,
            properties=properties or {},
        )
        db.add(relation)
        await db.flush()
        return relation

    async def get_entity_neighborhood(
        self,
        db: AsyncSession,
        entity_id: UUID,
        max_hops: int = 2,
    ) -> Dict[str, Any]:
        """Get the neighborhood of an entity up to N hops."""
        visited_entities = set()
        entities = []
        relations = []

        await self._traverse(
            db, entity_id, max_hops, 0, visited_entities, entities, relations
        )

        return {
            "entities": entities,
            "relations": relations,
        }

    async def _traverse(
        self,
        db: AsyncSession,
        entity_id: UUID,
        max_hops: int,
        current_hop: int,
        visited: set,
        entities: list,
        relations: list,
    ):
        """Recursively traverse the graph."""
        if current_hop > max_hops or entity_id in visited:
            return

        visited.add(entity_id)

        # Get entity
        result = await db.execute(select(KGEntity).where(KGEntity.id == entity_id))
        entity = result.scalar_one_or_none()
        if not entity:
            return

        entities.append({
            "id": str(entity.id),
            "name": entity.name,
            "type": entity.entity_type,
            "description": entity.description,
        })

        # Get outgoing relations
        result = await db.execute(
            select(KGRelation).where(KGRelation.source_entity_id == entity_id)
        )
        for rel in result.scalars().all():
            relations.append({
                "source": str(rel.source_entity_id),
                "target": str(rel.target_entity_id),
                "type": rel.relation_type,
                "confidence": rel.confidence,
            })
            await self._traverse(
                db, rel.target_entity_id, max_hops,
                current_hop + 1, visited, entities, relations,
            )

        # Get incoming relations
        result = await db.execute(
            select(KGRelation).where(KGRelation.target_entity_id == entity_id)
        )
        for rel in result.scalars().all():
            relations.append({
                "source": str(rel.source_entity_id),
                "target": str(rel.target_entity_id),
                "type": rel.relation_type,
                "confidence": rel.confidence,
            })
            await self._traverse(
                db, rel.source_entity_id, max_hops,
                current_hop + 1, visited, entities, relations,
            )

    async def find_similar_entities(
        self,
        db: AsyncSession,
        query: str,
        k: int = 10,
    ) -> List[Dict[str, Any]]:
        """Find entities similar to a query using embedding similarity."""
        query_embedding = await self.embedding_manager.embed_query(query)

        sql = text("""
            SELECT
                id, name, entity_type, description, properties,
                1 - (embedding <=> :query_embedding::vector) as similarity
            FROM kg_entities
            ORDER BY embedding <=> :query_embedding::vector
            LIMIT :k
        """)

        result = await db.execute(sql, {
            "query_embedding": str(query_embedding),
            "k": k,
        })

        entities = []
        for row in result.fetchall():
            entities.append({
                "id": str(row.id),
                "name": row.name,
                "type": row.entity_type,
                "description": row.description,
                "similarity": float(row.similarity),
            })

        return entities

    async def to_networkx(self, db: AsyncSession) -> nx.DiGraph:
        """Export the knowledge graph as a NetworkX directed graph."""
        G = nx.DiGraph()

        # Add entities as nodes
        result = await db.execute(select(KGEntity))
        for entity in result.scalars().all():
            G.add_node(
                str(entity.id),
                name=entity.name,
                type=entity.entity_type,
                description=entity.description or "",
            )

        # Add relations as edges
        result = await db.execute(select(KGRelation))
        for rel in result.scalars().all():
            G.add_edge(
                str(rel.source_entity_id),
                str(rel.target_entity_id),
                type=rel.relation_type,
                confidence=rel.confidence,
            )

        return G

    async def get_stats(self, db: AsyncSession) -> Dict[str, int]:
        """Get knowledge graph statistics."""
        entity_count = await db.execute(text("SELECT COUNT(*) FROM kg_entities"))
        relation_count = await db.execute(text("SELECT COUNT(*) FROM kg_relations"))

        return {
            "total_entities": entity_count.scalar(),
            "total_relations": relation_count.scalar(),
        }
