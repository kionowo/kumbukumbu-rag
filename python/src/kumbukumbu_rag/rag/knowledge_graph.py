"""Lightweight Knowledge Graph structures and service for RAG tests.

Implements simple in-memory entity and relationship tracking plus a
KnowledgeGraph class that stores nodes and edges. This is intentionally
minimal but type-safe and test-focused.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


class EntityType(str, Enum):
    PERSON = "person"
    ORG = "organization"
    CONCEPT = "concept"
    LAW = "law"


class RelationType(str, Enum):
    MENTIONS = "mentions"
    DEFINES = "defines"
    RELATED_TO = "related_to"
    REFERENCES = "references"


class Entity(BaseModel):
    id: str
    name: str
    type: EntityType = Field(default=EntityType.CONCEPT)


class Relationship(BaseModel):
    source: str
    target: str
    relation: RelationType
    evidence: Optional[str] = None


class KnowledgeGraph(BaseModel):
    """A tiny in-memory graph for tests."""

    entities: Dict[str, Entity] = Field(default_factory=dict)
    edges: List[Relationship] = Field(default_factory=list)

    def upsert_entity(self, entity: Entity) -> Entity:
        self.entities[entity.id] = entity
        return entity

    def add_relationship(self, rel: Relationship) -> None:
        self.edges.append(rel)

    def get_neighbors(self, entity_id: str) -> List[Tuple[Entity, Relationship]]:
        out: List[Tuple[Entity, Relationship]] = []
        for e in self.edges:
            if e.source == entity_id and e.target in self.entities:
                out.append((self.entities[e.target], e))
        return out

    def query(self, name_contains: str) -> List[Entity]:
        needle = (name_contains or "").lower()
        return [e for e in self.entities.values() if needle in e.name.lower()]
