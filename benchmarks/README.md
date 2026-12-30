# Python benchmarks

`python benchmarks/compare_chunking.py` times Rust and Python chunking and
writes `benchmark_report.txt`. The `benchmark` job of `python-tests.yml` runs it.

The Rust benchmarks are in `rust/core/benches`:
`cargo bench --manifest-path rust/Cargo.toml -p kumbukumbu-rag-core`.
