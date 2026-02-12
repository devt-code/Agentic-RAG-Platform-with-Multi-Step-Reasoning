"""Entity and relation extraction from text using LLM and NLP."""

from typing import Any, Dict, List, Optional, Tuple

from loguru import logger
from pydantic import BaseModel, Field

from app.core.llm import LLMManager


class ExtractedEntity(BaseModel):
    """An extracted entity."""
    name: str
    entity_type: str
    description: str = ""
    properties: Dict[str, Any] = Field(default_factory=dict)


class ExtractedRelation(BaseModel):
    """An extracted relation between entities."""
    source: str
    target: str
    relation_type: str
    properties: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = 1.0


class ExtractionResult(BaseModel):
    """Result of entity/relation extraction."""
    entities: List[ExtractedEntity] = Field(default_factory=list)
    relations: List[ExtractedRelation] = Field(default_factory=list)


class EntityExtractor:
    """
    Extract entities and relationships from text using LLM-based extraction.
    
    Supports:
    - Named entity recognition (people, organizations, concepts, etc.)
    - Relation extraction between entities
    - Property extraction for entities
    - Coreference resolution
    """

    def __init__(self, llm_manager: Optional[LLMManager] = None):
        self.llm = llm_manager or LLMManager(temperature=0.0)

    async def extract(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
        relation_types: Optional[List[str]] = None,
    ) -> ExtractionResult:
        """Extract entities and relations from text."""
        if not entity_types:
            entity_types = [
                "Person", "Organization", "Location", "Technology",
                "Concept", "Product", "Event", "Date", "Metric",
            ]

        if not relation_types:
            relation_types = [
                "works_for", "located_in", "part_of", "created_by",
                "related_to", "depends_on", "successor_of", "has_property",
                "causes", "used_for", "compared_to", "contains",
            ]

        prompt = f"""Extract entities and relationships from the following text.

Text:
{text[:4000]}

Entity types to look for: {', '.join(entity_types)}
Relation types to look for: {', '.join(relation_types)}

Format your response as:

ENTITIES:
- NAME: [entity name] | TYPE: [entity type] | DESC: [brief description]
...

RELATIONS:
- SOURCE: [source entity name] | TARGET: [target entity name] | TYPE: [relation type] | CONF: [0.0-1.0]
...

Rules:
- Extract all significant entities mentioned in the text
- Only extract relations that are explicitly stated or strongly implied
- Confidence should reflect how explicitly the relation is stated
- Normalize entity names (e.g., "Dr. Smith" and "Smith" should be the same entity)
- Include a brief description for each entity"""

        response = await self.llm.generate(prompt)
        result = self._parse_extraction(response)

        logger.info(
            f"Extracted {len(result.entities)} entities and "
            f"{len(result.relations)} relations"
        )
        return result

    async def extract_from_chunks(
        self,
        chunks: List[str],
        entity_types: Optional[List[str]] = None,
    ) -> ExtractionResult:
        """Extract and merge entities/relations from multiple chunks."""
        all_entities = {}
        all_relations = []

        for chunk in chunks:
            result = await self.extract(chunk, entity_types)

            # Merge entities (deduplicate by name)
            for entity in result.entities:
                key = entity.name.lower().strip()
                if key in all_entities:
                    # Merge properties
                    existing = all_entities[key]
                    existing.properties.update(entity.properties)
                    if entity.description and not existing.description:
                        existing.description = entity.description
                else:
                    all_entities[key] = entity

            all_relations.extend(result.relations)

        # Deduplicate relations
        unique_relations = self._deduplicate_relations(all_relations)

        return ExtractionResult(
            entities=list(all_entities.values()),
            relations=unique_relations,
        )

    def _parse_extraction(self, response: str) -> ExtractionResult:
        """Parse LLM extraction response."""
        entities = []
        relations = []
        section = None

        for line in response.strip().split("\n"):
            line = line.strip()
            if not line:
                continue

            if line.upper().startswith("ENTITIES"):
                section = "entities"
                continue
            elif line.upper().startswith("RELATIONS"):
                section = "relations"
                continue

            if section == "entities" and line.startswith("- "):
                entity = self._parse_entity_line(line[2:])
                if entity:
                    entities.append(entity)

            elif section == "relations" and line.startswith("- "):
                relation = self._parse_relation_line(line[2:])
                if relation:
                    relations.append(relation)

        return ExtractionResult(entities=entities, relations=relations)

    def _parse_entity_line(self, line: str) -> Optional[ExtractedEntity]:
        """Parse a single entity line."""
        try:
            parts = {}
            for segment in line.split("|"):
                segment = segment.strip()
                if ":" in segment:
                    key, value = segment.split(":", 1)
                    parts[key.strip().upper()] = value.strip()

            if "NAME" in parts and "TYPE" in parts:
                return ExtractedEntity(
                    name=parts["NAME"],
                    entity_type=parts["TYPE"],
                    description=parts.get("DESC", ""),
                )
        except Exception:
            pass
        return None

    def _parse_relation_line(self, line: str) -> Optional[ExtractedRelation]:
        """Parse a single relation line."""
        try:
            parts = {}
            for segment in line.split("|"):
                segment = segment.strip()
                if ":" in segment:
                    key, value = segment.split(":", 1)
                    parts[key.strip().upper()] = value.strip()

            if "SOURCE" in parts and "TARGET" in parts and "TYPE" in parts:
                confidence = 1.0
                if "CONF" in parts:
                    try:
                        confidence = float(parts["CONF"])
                    except ValueError:
                        pass

                return ExtractedRelation(
                    source=parts["SOURCE"],
                    target=parts["TARGET"],
                    relation_type=parts["TYPE"],
                    confidence=confidence,
                )
        except Exception:
            pass
        return None

    def _deduplicate_relations(
        self, relations: List[ExtractedRelation]
    ) -> List[ExtractedRelation]:
        """Deduplicate relations, keeping highest confidence."""
        seen = {}
        for rel in relations:
            key = (
                rel.source.lower().strip(),
                rel.target.lower().strip(),
                rel.relation_type.lower().strip(),
            )
            if key not in seen or seen[key].confidence < rel.confidence:
                seen[key] = rel
        return list(seen.values())
