# Multi-stage Dockerfile for Rust chunking module and RAG components

# Stage 1: Builder
# Pinned, and pinned to what `rust:latest` already resolved to: Rust 1.99 on
# Debian trixie. `latest` moved twice under this file without a commit — the
# compiler on every release, and the Debian base from bookworm to trixie — and
# a new compiler brings new clippy lints and new warnings, so a build could go
# red with nobody having touched the code. Raise it deliberately: bump the
# version, run the tests, commit the two together.
FROM rust:1.99-trixie AS builder

WORKDIR /workspace

# Install build dependencies
RUN apt-get update && apt-get install -y \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy workspace files
COPY Cargo.toml Cargo.lock ./
COPY core ./core
COPY server ./server
COPY python ./python
COPY cli ./cli

# Build the project (with PyO3 ABI3 compatibility for Python 3.13)
RUN PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 cargo build --release --workspace

# Stage 2: Development/Testing
FROM rust:1.99-trixie

WORKDIR /workspace

# Install development dependencies and hot-reload tools
RUN apt-get update && apt-get install -y \
    pkg-config \
    libssl-dev \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && cargo install cargo-watch

# Set PyO3 environment for ABI3 forward compatibility
ENV PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1

# Copy built artifacts from builder
COPY --from=builder /workspace/target ./target
COPY --from=builder /workspace/Cargo.toml Cargo.lock ./
COPY --from=builder /workspace/core ./core
COPY --from=builder /workspace/server ./server
COPY --from=builder /workspace/python ./python
COPY --from=builder /workspace/cli ./cli

# Default command: sleep for exec mode (hot reload with docker-compose exec)
CMD ["sleep", "infinity"]

