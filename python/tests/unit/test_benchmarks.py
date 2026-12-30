"""Performance benchmark tests for RAG components."""

import asyncio
import time
from typing import List

import pytest


class TestEmbeddingBenchmarks:
    """Benchmark embedding generation performance."""

    @pytest.mark.benchmark
    @pytest.mark.slow
    async def test_dummy_embedding_throughput(self, embedding_backend, sample_texts):
        """Benchmark dummy embedding throughput."""
        texts = sample_texts * 100  # 500 texts

        start = time.perf_counter()
        embeddings = await embedding_backend.embed(texts)
        elapsed = time.perf_counter() - start

        # Calculate throughput
        throughput = len(texts) / elapsed
        print(f"Embedding throughput: {throughput:.0f} texts/sec")

        assert len(embeddings) == len(texts)
        assert elapsed > 0
        # Every text got a vector of the provider's width, and none is empty.
        assert all(len(e) == embedding_backend.dims for e in embeddings)
        assert any(any(v != 0.0 for v in e) for e in embeddings)
        # No throughput floor. It used to require 100 texts/sec, which is a
        # property of the machine and of the provider, not of this code: a local
        # ONNX model on a CPU does about 37, and the assertion turned "a slower
        # provider is configured" into "the code is broken". A performance gate
        # belongs in benchmarks/, against a known machine.

    @pytest.mark.benchmark
    async def test_embedding_batch_sizes(self, embedding_backend):
        """Benchmark different batch sizes."""
        batch_sizes = [1, 10, 100, 1000]
        results = {}

        for batch_size in batch_sizes:
            texts = ["Sample text"] * batch_size

            start = time.perf_counter()
            embeddings = await embedding_backend.embed(texts)
            elapsed = time.perf_counter() - start

            throughput = batch_size / elapsed
            results[batch_size] = throughput

            assert len(embeddings) == batch_size

        print(f"Embedding throughput by batch size: {results}")
        # No ordering assertion. Batching wins big against a network provider,
        # where it saves round-trips, and not at all against a local model on a
        # CPU, which is compute-bound — measured here at 55/s for a batch of one
        # and 46/s for a batch of a thousand. Requiring the second to beat the
        # first asserts which KIND of provider is configured, which is not this
        # test's business. What it checks is that every batch size returns the
        # right number of vectors, above.
        assert set(results) == set(batch_sizes)


class TestVectorSearchBenchmarks:
    """Benchmark vector search performance."""

    @pytest.mark.benchmark
    def test_vector_similarity_calculation(self, sample_vectors, query_vector):
        """Benchmark vector similarity calculation."""
        iterations = 10000

        start = time.perf_counter()
        for _ in range(iterations):
            # Simulate cosine similarity
            for vec in sample_vectors:
                dot_product = sum(a * b for a, b in zip(query_vector, vec, strict=False))
                norm_q = sum(x**2 for x in query_vector) ** 0.5
                norm_v = sum(x**2 for x in vec) ** 0.5
                if norm_q > 0 and norm_v > 0:
                    _ = dot_product / (norm_q * norm_v)
        elapsed = time.perf_counter() - start

        # Calculate throughput
        total_comparisons = iterations * len(sample_vectors)
        throughput = total_comparisons / elapsed
        print(f"Vector similarity throughput: {throughput:.0f} comparisons/sec")

        assert elapsed > 0
        assert throughput > 10000

    @pytest.mark.benchmark
    def test_distance_metric_performance(self, sample_vectors, query_vector):
        """Benchmark different distance metrics."""
        metrics = {
            "cosine": self._cosine_similarity,
            "euclidean": self._euclidean_distance,
            "manhattan": self._manhattan_distance,
        }

        results = {}
        for metric_name, metric_fn in metrics.items():
            start = time.perf_counter()
            for _ in range(1000):
                for vec in sample_vectors:
                    metric_fn(query_vector, vec)
            elapsed = time.perf_counter() - start

            throughput = (1000 * len(sample_vectors)) / elapsed
            results[metric_name] = throughput

        print(f"Distance metric throughput: {results}")
        # All metrics should have reasonable throughput
        for throughput in results.values():
            assert throughput > 10000

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """Calculate cosine similarity."""
        dot_product = sum(x * y for x, y in zip(a, b, strict=False))
        norm_a = sum(x**2 for x in a) ** 0.5
        norm_b = sum(x**2 for x in b) ** 0.5
        if norm_a > 0 and norm_b > 0:
            return dot_product / (norm_a * norm_b)
        return 0.0

    @staticmethod
    def _euclidean_distance(a: List[float], b: List[float]) -> float:
        """Calculate Euclidean distance."""
        return sum((x - y) ** 2 for x, y in zip(a, b, strict=False)) ** 0.5

    @staticmethod
    def _manhattan_distance(a: List[float], b: List[float]) -> float:
        """Calculate Manhattan distance."""
        return sum(abs(x - y) for x, y in zip(a, b, strict=False))


class TestStringProcessingBenchmarks:
    """Benchmark string processing operations."""

    @pytest.mark.benchmark
    def test_text_normalization(self, long_text):
        """Benchmark text normalization."""
        text = long_text * 100

        start = time.perf_counter()
        for _ in range(100):
            # Simulate text normalization
            normalized = text.lower().strip()
            _ = normalized.split()
        elapsed = time.perf_counter() - start

        throughput = len(text.split()) * 100 / elapsed
        print(f"Text normalization throughput: {throughput:.0f} words/sec")

        assert elapsed > 0
        assert throughput > 100000

    @pytest.mark.benchmark
    def test_sentence_splitting(self, long_text):
        """Benchmark sentence splitting."""
        text = long_text * 10
        iterations = 100

        start = time.perf_counter()
        for _ in range(iterations):
            # Simulate sentence splitting
            _ = [s.strip() for s in text.split(".") if s.strip()]
        elapsed = time.perf_counter() - start

        total_chars = len(text) * iterations
        throughput = total_chars / elapsed
        print(f"Sentence splitting throughput: {throughput:.0f} chars/sec")

        assert elapsed > 0
        assert throughput > 1000000


class TestMemoryBenchmarks:
    """Benchmark memory usage."""

    @pytest.mark.memory
    def test_vector_storage_memory(self, sample_vectors):
        """Benchmark memory usage for vector storage."""
        import sys

        # Create large vector list
        large_vectors = sample_vectors * 10000

        size_bytes = sum(sys.getsizeof(v) for v in large_vectors)
        size_mb = size_bytes / (1024**2)
        print(f"Vector storage memory: {size_mb:.2f} MB for {len(large_vectors)} vectors")

        # Reasonable memory usage: ~8 bytes per float * 5 dims * 50000 vectors = ~2MB
        assert size_mb < 100

    @pytest.mark.memory
    def test_string_storage_memory(self, sample_documents):
        """Benchmark memory usage for string storage."""
        import sys

        # Replicate documents
        large_docs = sample_documents * 1000

        size_bytes = sum(sys.getsizeof(doc["text"]) + sys.getsizeof(doc["metadata"]) for doc in large_docs)
        size_mb = size_bytes / (1024**2)
        print(f"Document storage memory: {size_mb:.2f} MB for {len(large_docs)} documents")

        # Documents should be reasonably efficient
        assert size_mb < 50


class TestAsyncBenchmarks:
    """Benchmark async operations."""

    @pytest.mark.benchmark
    @pytest.mark.slow
    async def test_concurrent_operations(self, embedding_backend):
        """Benchmark concurrent async operations."""
        texts = ["Sample text"] * 100

        start = time.perf_counter()
        # Simulate concurrent embedding calls
        tasks = [embedding_backend.embed(texts[i : i + 10]) for i in range(0, len(texts), 10)]
        results = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - start

        total_texts = sum(len(r) for r in results)
        throughput = total_texts / elapsed
        print(f"Concurrent async throughput: {throughput:.0f} texts/sec")

        assert len(results) == 10
        assert elapsed > 0
        assert total_texts == len(texts), "every text came back from a concurrent call"
        # Same reason as above: no floor on a number the provider and the CPU
        # decide. What this test is for is that concurrent calls all complete
        # and return everything.

    @pytest.mark.benchmark
    async def test_async_task_scheduling(self):
        """Benchmark async task scheduling overhead."""
        iterations = 1000

        async def dummy_task():
            return 42

        start = time.perf_counter()
        tasks = [dummy_task() for _ in range(iterations)]
        results = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - start

        throughput = iterations / elapsed
        print(f"Async task scheduling: {throughput:.0f} tasks/sec")

        assert len(results) == iterations
        assert elapsed > 0
        assert throughput > 1000


class TestConfigurationBenchmarks:
    """Benchmark configuration operations."""

    @pytest.mark.benchmark
    def test_config_creation(self):
        """Benchmark RAGServiceConfig creation."""
        from kumbukumbu_rag import RAGServiceConfig

        iterations = 10000

        start = time.perf_counter()
        for _ in range(iterations):
            _ = RAGServiceConfig()
        elapsed = time.perf_counter() - start

        throughput = iterations / elapsed
        print(f"Config creation throughput: {throughput:.0f} configs/sec")

        assert elapsed > 0
        assert throughput > 1000

    @pytest.mark.benchmark
    def test_config_validation(self):
        """Benchmark RAGServiceConfig validation."""
        from kumbukumbu_rag import (
            ChunkingSettings,
            EmbeddingConfig,
            RAGServiceConfig,
            VectorStoreConfig,
        )

        iterations = 1000

        start = time.perf_counter()
        for _ in range(iterations):
            _ = RAGServiceConfig(
                chunking=ChunkingSettings(strategy="sentence"),
                # No provider is involved here — this measures how fast a
                # config object is built — so the width is a literal, and the
                # two must agree with each other.
                embedding=EmbeddingConfig(dims=1536),
                vectorstore=VectorStoreConfig(dimension=1536),
            )
        elapsed = time.perf_counter() - start

        throughput = iterations / elapsed
        print(f"Config validation throughput: {throughput:.0f} configs/sec")

        assert elapsed > 0
        assert throughput > 100


class TestLatencyMeasurements:
    """Measure operation latencies."""

    @pytest.mark.benchmark
    async def test_embedding_latency_percentiles(self, embedding_backend, sample_texts):
        """Measure embedding latency percentiles."""
        latencies = []

        for text in sample_texts * 100:
            start = time.perf_counter()
            await embedding_backend.embed([text])
            latency = (time.perf_counter() - start) * 1000  # Convert to ms

            latencies.append(latency)

        latencies.sort()
        p50 = latencies[len(latencies) // 2]
        p95 = latencies[int(len(latencies) * 0.95)]
        p99 = latencies[int(len(latencies) * 0.99)]

        print(f"Embedding latencies - P50: {p50:.3f}ms, P95: {p95:.3f}ms, P99: {p99:.3f}ms")

        assert p50 > 0
        assert p95 >= p50
        assert p99 >= p95
