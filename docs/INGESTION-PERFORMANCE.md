# Ingestion against Qdrant: one durable write per document

Ingestion stages each document on its own — chunk, embed, upsert under a new
version, switch, then delete the superseded version. The upsert **waits** for
Qdrant to persist it, deliberately: staging has to know the replacement landed
before anything is removed.

That makes ingestion throughput a function of how long a durable write takes on
the storage under Qdrant. Measured on a machine where `fsync` costs
about 120 ms:

| | 100 documents |
|---|---|
| embedding alone (local all-MiniLM-L6-v2, CPU) | 2.2 s |
| full pipeline, in-memory store | 2.5 s |
| full pipeline, Qdrant | 34 s |

The pipeline itself costs nothing over the embedding. The Qdrant column is 100
durable writes. On storage with a sub-millisecond `fsync` the same run is
embedding-bound — a single-point upsert costs 2.8 ms when it does not wait, and
112 ms when it does, on the same machine.

**Two durable writes per document had been one too many.** The cleanup that
deletes the superseded version was waiting as well, at 165 ms a call, for a
guarantee nothing needed: the purge is retried, logged if it never lands, and
re-run by the next ingest of the same document, which deletes every version but
the current one and heals it. It is queued now (`wait=False`), which took a
500-document ingest from 433 s to 132 s here.

If ingestion is slow, measure `fsync` on the volume Qdrant writes to before
looking at the pipeline:

```python
import os, tempfile, time
fd, path = tempfile.mkstemp(dir="/var/lib/qdrant")
t0 = time.perf_counter()
for _ in range(20):
    os.write(fd, b"x" * 4096); os.fsync(fd)
print(f"{(time.perf_counter() - t0) / 20 * 1000:.1f} ms per fsync")
```
