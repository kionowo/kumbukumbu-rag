"""Unit tests for rag/entity_extractor.py module."""

from kumbukumbu_rag.rag.entity_extractor import EntityExtractor
from kumbukumbu_rag.rag.knowledge_graph import EntityType


class TestEntityExtractor:
    def test_extract_basic(self):
        extractor = EntityExtractor()
        entities = extractor.extract(["John went to Paris and met Alice."])
        names = {e.name for e in entities}
        assert "John" in names
        assert "Paris" in names
        assert "Alice" in names

    def test_extract_deduplication(self):
        extractor = EntityExtractor()
        entities = extractor.extract(["John met John at the store."])
        john_count = sum(1 for e in entities if e.name == "John")
        assert john_count == 1

    def test_extract_empty(self):
        extractor = EntityExtractor()
        entities = extractor.extract([])
        assert entities == []

    def test_extract_no_entities(self):
        extractor = EntityExtractor()
        entities = extractor.extract(["all lowercase text here."])
        assert entities == []

    def test_extract_short_names_ignored(self):
        extractor = EntityExtractor()
        # "Al" is only 2 chars, should be ignored (regex needs 3+)
        entities = extractor.extract(["Al went home."])
        names = {e.name for e in entities}
        assert "Al" not in names

    def test_entity_type_is_concept(self):
        extractor = EntityExtractor()
        entities = extractor.extract(["The Machine Learning concept."])
        for e in entities:
            assert e.type == EntityType.CONCEPT

    def test_extract_multiple_texts(self):
        extractor = EntityExtractor()
        entities = extractor.extract(["Hello from John.", "Meeting with Alice."])
        names = {e.name for e in entities}
        assert "John" in names
        assert "Alice" in names

    def test_extract_none_text(self):
        extractor = EntityExtractor()
        entities = extractor.extract([None, "Hello World"])
        names = {e.name for e in entities}
        assert "Hello" in names or "World" in names

    def test_entity_id_lowercase(self):
        extractor = EntityExtractor()
        entities = extractor.extract(["Test Entity"])
        for e in entities:
            assert e.id == e.name.lower()
