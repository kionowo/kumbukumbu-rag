"""Entity extraction utilities used by Knowledge Graph RAG tests.

A minimal rule-based extractor to keep dependencies light while providing
predictable outputs for tests.
"""

from __future__ import annotations

import re
from typing import Iterable, List

from pydantic import BaseModel

from .knowledge_graph import Entity, EntityType


class EntityExtractor(BaseModel):
    """Simple extractor that treats Capitalized Words as entities.

    In a real system, you'd plug in spaCy, transformers, or an LLM. Here we
    just implement a deterministic extractor for unit testing.
    """

    def extract(self, texts: Iterable[str]) -> List[Entity]:
        entities: List[Entity] = []
        seen: set[str] = set()
        for t in texts:
            for m in re.finditer(r"\b([A-Z][a-zA-Z]{2,})\b", t or ""):
                name = m.group(1)
                if name not in seen:
                    seen.add(name)
                    entities.append(Entity(id=name.lower(), name=name, type=EntityType.CONCEPT))
        return entities
