"""Graph-based retrieval combining vector search with knowledge graph traversal."""

from typing import Any, Dict, List, Optional
from uuid import UUID

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.embeddings import EmbeddingManager
from app.core.llm import LLMManager
from app.graph_rag.knowledge_graph import KnowledgeGraphManager


class GraphRetriever:
    """
    Retriever that combines traditional vector search with knowledge graph traversal.
    
    Workflow:
    1. Find relevant entities via embedding similarity
    2. Traverse the graph to find connected entities and relations
    3. Build a context-rich response from graph structure
    4. Combine with vector search results for comprehensive retrieval
    """

    def __init__(
        self,
        kg_manager: Optional[KnowledgeGraphManager] = None,
        llm_manager: Optional[LLMManager] = None,
        embedding_manager: Optional[EmbeddingManager] = None,
    ):
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.kg_manager = kg_manager or KnowledgeGraphManager(self.embedding_manager)
        self.llm = llm_manager or LLMManager()

    async def retrieve(
        self,
        db: AsyncSession,
        query: str,
        max_entities: int = 20,
        max_hops: int = 2,
    ) -> Dict[str, Any]:
        """
        Retrieve relevant entities and relations from the knowledge graph.
        """
        # Step 1: Find relevant entities
        similar_entities = await self.kg_manager.find_similar_entities(
            db, query, k=min(5, max_entities)
        )

        if not similar_entities:
            return {"entities": [], "relations": [], "context": ""}

        # Step 2: Expand via graph traversal
        all_entities = {}
        all_relations = []

        for entity in similar_entities:
            entity_id = UUID(entity["id"])
            neighborhood = await self.kg_manager.get_entity_neighborhood(
                db, entity_id, max_hops=max_hops
            )

            for e in neighborhood["entities"]:
                all_entities[e["id"]] = e
            all_relations.extend(neighborhood["relations"])

        # Limit results
        entities_list = list(all_entities.values())[:max_entities]

        # Deduplicate relations
        seen_relations = set()
        unique_relations = []
        for rel in all_relations:
            key = (rel["source"], rel["target"], rel["type"])
            if key not in seen_relations:
                seen_relations.add(key)
                unique_relations.append(rel)

        # Step 3: Generate context summary
        context = await self._generate_graph_context(
            query, entities_list, unique_relations
        )

        return {
            "entities": entities_list,
            "relations": unique_relations,
            "context": context,
        }

    async def _generate_graph_context(
        self,
        query: str,
        entities: List[Dict[str, Any]],
        relations: List[Dict[str, Any]],
    ) -> str:
        """Generate a natural language summary of the graph context."""
        if not entities:
            return ""

        # Build entity-name map for readable output
        entity_names = {e["id"]: e["name"] for e in entities}

        graph_description = "Knowledge Graph Information:\n\nEntities:\n"
        for entity in entities[:15]:
            desc = f"- {entity['name']} ({entity['type']})"
            if entity.get("description"):
                desc += f": {entity['description']}"
            graph_description += desc + "\n"

        graph_description += "\nRelationships:\n"
        for rel in relations[:20]:
            source_name = entity_names.get(rel["source"], "Unknown")
            target_name = entity_names.get(rel["target"], "Unknown")
            graph_description += (
                f"- {source_name} --[{rel['type']}]--> {target_name} "
                f"(confidence: {rel['confidence']:.2f})\n"
            )

        prompt = f"""Based on the following knowledge graph information, provide a concise
summary relevant to the query.

Query: {query}

{graph_description}

Provide a 2-3 sentence summary of the most relevant relationships and entities:"""

        try:
            return await self.llm.generate(prompt)
        except Exception as e:
            logger.warning(f"Graph context generation failed: {e}")
            return graph_description

    async def find_paths(
        self,
        db: AsyncSession,
        source_query: str,
        target_query: str,
        max_depth: int = 4,
    ) -> List[List[Dict[str, Any]]]:
        """Find paths between two entities in the knowledge graph."""
        # Find source and target entities
        source_entities = await self.kg_manager.find_similar_entities(
            db, source_query, k=3
        )
        target_entities = await self.kg_manager.find_similar_entities(
            db, target_query, k=3
        )

        if not source_entities or not target_entities:
            return []

        # Use NetworkX for path finding
        graph = await self.kg_manager.to_networkx(db)

        paths = []
        for source in source_entities[:2]:
            for target in target_entities[:2]:
                try:
                    import networkx as nx
                    for path in nx.all_simple_paths(
                        graph, source["id"], target["id"],
                        cutoff=max_depth
                    ):
                        path_details = []
                        for node_id in path:
                            node_data = graph.nodes[node_id]
                            path_details.append({
                                "id": node_id,
                                "name": node_data.get("name", "Unknown"),
                                "type": node_data.get("type", "Unknown"),
                            })
                        paths.append(path_details)
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue

        return paths[:5]  # Limit to top 5 paths
