# Contributing to Kumbukumbu RAG

Bug reports, documentation fixes and code are welcome. For a large change, open
an issue first.

## Set up

Python 3.12, 3.13 or 3.14, and Rust through rustup (`rust/rust-toolchain.toml` names the
version it installs).

```bash
git clone https://github.com/kionowo/kumbukumbu-rag
cd kumbukumbu-rag
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
```

The install compiles the bindings. Run it again after a change in `rust/`.

## Check a change

These are the commands CI runs:

```bash
black --check python/src/kumbukumbu_rag python/tests
isort --check-only python/src/kumbukumbu_rag python/tests
ruff check python/src/kumbukumbu_rag python/tests
mypy python/src/kumbukumbu_rag --ignore-missing-imports
pytest python/tests

cd rust
cargo fmt -p kumbukumbu-rag-core -p kumbukumbu-rag -p kumbukumbu-rag-cli -p kumbukumbu-rag-server -- --check
cargo clippy --all --all-targets --all-features -- -D warnings
cargo test --all --all-features
cargo audit --deny warnings
```

`pytest` fails under 70 % coverage. Tests that need a service or a key
(Qdrant, an embeddings API) skip when it is missing. Rust unit tests live
beside the code, Rust integration tests in `rust/core/tests`, Python tests in
`python/tests`.

## Commit Guidelines

Use descriptive commit messages:

```
[type] Short description

Longer explanation if needed. Explain the why, not the what.

- Bullet point for complex changes
- Another point if needed

```

Types: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`

## Pull requests

Say what changes and why, add a test that fails without the change, and update
the documentation it makes wrong. A new dependency needs a licence compatible
with Apache-2.0 and an active maintainer.

## License

By contributing to Kumbukumbu RAG, you agree that your contributions will be
licensed under the project's Apache License 2.0 (see `LICENSE`).
