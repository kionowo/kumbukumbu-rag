# Releasing

A release is a `vX.Y.Z` tag. PyPI, crates.io and the Docker images are
separate, deliberate steps, rehearsed first.

Once: on PyPI, a trusted publisher for the project `kumbukumbu-rag` (owner
`kionowo`, repository `kumbukumbu-rag`, workflow `release.yml`, no
environment); in this repository, the secret `CARGO_REGISTRY_TOKEN`.

1. **The version**, the same in `pyproject.toml`, `rust/Cargo.toml` and
   `python/src/kumbukumbu_rag/__init__.py`; `cargo check` writes it to
   `rust/Cargo.lock`. Date it in `CHANGELOG.md` and write
   `docs/RELEASE-NOTES-X.Y.Z.md`.
2. **The tag**. `release.yml` runs the CI, builds and tests the wheels, builds
   the binaries, and creates the GitHub release.

   ```bash
   git tag -a vX.Y.Z -m "kumbukumbu-rag X.Y.Z" && git push origin vX.Y.Z
   ```
3. **PyPI**, on the tag: the rehearsal, then the upload.

   ```bash
   gh workflow run release.yml --ref vX.Y.Z
   gh workflow run release.yml --ref vX.Y.Z -f dry_run=false
   ```
4. **crates.io**, on the tag: the rehearsal, then the upload.

   ```bash
   gh workflow run publish-crates-io.yml --ref vX.Y.Z
   gh workflow run publish-crates-io.yml --ref vX.Y.Z -f dry_run=false
   ```

5. **The Docker images**, on the tag: the rehearsal, then the push to
   `ghcr.io/kionowo/kumbukumbu-rag`.

   ```bash
   gh workflow run publish-images.yml --ref vX.Y.Z
   gh workflow run publish-images.yml --ref vX.Y.Z -f dry_run=false
   ```

   After the first push only: GitHub creates the package private. Make it public
   in the package's settings, once.

A version on either index is permanent. A real publish anywhere but on the tag
is refused.
