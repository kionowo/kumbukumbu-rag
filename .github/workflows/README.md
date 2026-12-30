# GitHub Actions CI/CD Workflows

The workflows run natively on GitHub runners (`actions/setup-python`,
`dtolnay/rust-toolchain`); only the images need Docker. The suites run **on demand** (`workflow_dispatch`)
and before every release.

## The suites

### Python Tests (`python-tests.yml`)
- **test-with-bindings** (Python 3.12, 3.13 and 3.14, on Linux, Windows and
  macOS): `pip install -e '.[dev]'`, which compiles the Rust bindings (maturin
  is the build backend), then black / isort / ruff / mypy, then `pytest
  python/tests` with the coverage floor from `pyproject.toml`.
- **benchmark**: the Python benchmark scripts, on manual dispatch only.

### Rust Tests (`rust-tests.yml`)
- **test**: `cargo fmt --check` on the four workspace packages, `cargo test`
  (lib + all-features), `cargo bench`, `cargo clippy -D warnings`.
- **audit**: `cargo audit --deny warnings`.
- **coverage**: `cargo tarpaulin` (installed via `taiki-e/install-action`).

### CI Integration (`ci.yml`)
Runs the two suites above and `docker.yml` **as they are defined** (`workflow_call`), then a **CI Passed** gate. It holds no job of its own, so it cannot
drift from them.

### Docker images (`docker.yml`)
Builds one image per supported Python, on Intel/AMD and on ARM, and runs each. It pushes nothing.

### Others
- `guards.yml` — repository guards (no Rust build).
- `docs.yml` — both documentations build without a warning.
- `release.yml` — on a tag: wheels, binaries, GitHub release; PyPI by hand.
- `publish-images.yml` — the Docker images on ghcr.io, by hand on a tag.
- `publish-crates-io.yml` — the Rust core on crates.io, by hand on a tag.

The release procedure is in [`docs/RELEASING.md`](../../docs/RELEASING.md).

## Caching

- **Cargo**: `Swatinem/rust-cache`, one cache per job, pruned of what the
  current `Cargo.lock` no longer uses.
- **pip**: `~/.cache/pip`, keyed on `pyproject.toml` and the Python version.

## Secrets

- `CARGO_REGISTRY_TOKEN`: crates.io. PyPI needs none (Trusted Publishing).
