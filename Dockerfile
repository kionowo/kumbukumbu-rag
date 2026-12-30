# syntax=docker/dockerfile:1.4
# Kumbukumbu RAG Multi-stage Build
# Python + Rust components for production
#
# One image per supported Python, 3.12 unless told otherwise:
#   docker build --build-arg PYTHON_VERSION=3.14 -t kumbukumbu-rag:py3.14 .
ARG PYTHON_VERSION=3.12

# Stage 1: Rust Builder
# Builds all Rust binaries AND the maturin wheel for the Python extension.
# Always on the oldest supported Python: the wheel is abi3, so the same one runs
# on every later version, and the images share this stage.
FROM python:3.12-slim AS rust-builder

WORKDIR /workspace

# Rust toolchain (rustup, pinned) + Python/OpenSSL build deps + patchelf.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    gcc \
    g++ \
    pkg-config \
    libssl-dev \
    python3-dev \
    patchelf \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.99.0
ENV PATH="/root/.cargo/bin:${PATH}"

# Install maturin for building the PyO3 extension wheel
RUN pip install --no-cache-dir maturin

# Copy Rust workspace
COPY rust/Cargo.toml rust/Cargo.lock ./rust/
COPY rust/core ./rust/core
COPY rust/cli ./rust/cli
COPY rust/server ./rust/server
COPY rust/python ./rust/python

# kumbukumbu-embeddings is a git dependency: cargo fetches it from its public
# repository, at the revision rust/Cargo.lock records.
# Build Rust binaries (server + cli)
RUN cd rust && cargo build --release --workspace

# Build the Python extension wheel via maturin. Drive the build from the
# ROOT pyproject.toml (its [tool.maturin] has the correct paths:
# manifest-path = rust/python/Cargo.toml, python-source = python/src).
COPY pyproject.toml README.md ./
COPY python ./python
RUN maturin build --release -i python3.12 --out /workspace/wheels

# Stage 1b: ONNX assets — the ONNX Runtime shared library (the `ort` crate
# uses load-dynamic) and the quantized ms-marco-MiniLM-L-6-v2 cross-encoder
# the local reranker scores (query, passage) pairs with. Fetched in a
# throwaway stage so the runtime image needs no curl.
FROM debian:bookworm-slim AS onnx-assets

# ⚠ ort 2.0.0-rc.11 (load-dynamic) DEADLOCKS at Session::builder() against
# ONNX Runtime <= 1.23 instead of erroring — keep this >= 1.25.
#
# Taken from Microsoft's NuGet package, signed by Microsoft Corporation and
# countersigned by NuGet.org. The SHA-512 is that of the package whose signature
# was verified; a different file fails the build. To change the version: verify
# the new package (`dotnet nuget verify --all`), then pin its SHA-512.
ARG ONNXRUNTIME_VERSION=1.25.0
ARG ONNXRUNTIME_NUPKG_SHA512=15b4963111e4095e99f4556e55b9b4b2a22aa494c42d0ece510376af8365c07013b42b5a2bdc792ced3071877d2c2adb12a65efb9fbf7c2cbd2e0550a933cb20
# The cross-encoder at a pinned revision, each file checked. The model's SHA-256
# is Hugging Face's own LFS oid for it. To move: pick the new revision, download
# both files from it, pin both sums.
ARG RERANKER_REPO=Xenova/ms-marco-MiniLM-L-6-v2
ARG RERANKER_REVISION=a09144355adeed5f58c8ed011d209bf8ee5a1fec
ARG RERANKER_MODEL_SHA256=e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe
ARG RERANKER_TOKENIZER_SHA256=d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66
# Set by Docker to the architecture the image is built for.
ARG TARGETARCH
RUN case "$TARGETARCH" in amd64) ort=linux-x64 ;; arm64) ort=linux-arm64 ;; \
         *) echo "no ONNX Runtime for '$TARGETARCH'" >&2; exit 1 ;; esac \
    && apt-get update && apt-get install -y --no-install-recommends curl ca-certificates unzip \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /assets/lib /assets/licenses/onnxruntime /assets/models/reranker \
    && curl -fsSL --retry 3 -o /tmp/ort.nupkg \
       "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ONNXRUNTIME_VERSION}/microsoft.ml.onnxruntime.${ONNXRUNTIME_VERSION}.nupkg" \
    && echo "${ONNXRUNTIME_NUPKG_SHA512}  /tmp/ort.nupkg" | sha512sum -c - \
    && unzip -j /tmp/ort.nupkg \
       "runtimes/$ort/native/libonnxruntime.so" \
       "runtimes/$ort/native/libonnxruntime_providers_shared.so" -d /assets/lib \
    && unzip -j /tmp/ort.nupkg LICENSE ThirdPartyNotices.txt -d /assets/licenses/onnxruntime \
    && rm -f /tmp/ort.nupkg \
    && curl -fsSL --retry 3 -o /assets/models/reranker/model.onnx \
       "https://huggingface.co/${RERANKER_REPO}/resolve/${RERANKER_REVISION}/onnx/model_quantized.onnx" \
    && curl -fsSL --retry 3 -o /assets/models/reranker/tokenizer.json \
       "https://huggingface.co/${RERANKER_REPO}/resolve/${RERANKER_REVISION}/tokenizer.json" \
    && echo "${RERANKER_MODEL_SHA256}  /assets/models/reranker/model.onnx" | sha256sum -c - \
    && echo "${RERANKER_TOKENIZER_SHA256}  /assets/models/reranker/tokenizer.json" | sha256sum -c -

# The embedding model: 384 dimensions, 50 languages. Its sequence length is 128,
# not the crate's default of 256, which is all-MiniLM's.
ARG EMBEDDING_MODEL_REPO=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
ARG EMBEDDING_MODEL_REVISION=e8f8c211226b894fcb81acc59f3b34ba3efd5f42
RUN mkdir -p /assets/models/embedding \
    && curl --fail --location --retry 3 \
       "https://huggingface.co/${EMBEDDING_MODEL_REPO}/resolve/${EMBEDDING_MODEL_REVISION}/onnx/model.onnx?download=true" \
       --output /assets/models/embedding/model.onnx \
    && curl --fail --location --retry 3 \
       "https://huggingface.co/${EMBEDDING_MODEL_REPO}/resolve/${EMBEDDING_MODEL_REVISION}/tokenizer.json?download=true" \
       --output /assets/models/embedding/tokenizer.json

# Stage 2: Python Builder
FROM python:${PYTHON_VERSION}-slim AS python-builder

WORKDIR /build

# Install Python build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy Python project files
COPY pyproject.toml README.md ./
COPY python ./python

# Install the pre-built maturin wheel from the Rust builder stage.
# This wheel already contains the compiled Rust extension, so there is no
# need to invoke maturin/Rust again.
COPY --from=rust-builder /workspace/wheels /tmp/wheels
RUN pip install --no-cache-dir /tmp/wheels/*.whl

# Install runtime Python dependencies explicitly (numpy, pydantic) so we
# never trigger a maturin source build, which would fail without a Rust
# toolchain in this stage.
RUN pip install --no-cache-dir "numpy>=2.0.0,<3.0.0" "pydantic>=2.12.0,<3.0.0"

# Stage 3: Runtime
FROM python:${PYTHON_VERSION}-slim
ARG PYTHON_VERSION

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/usr/local/bin:$PATH \
    PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1

# Create app user
RUN useradd -m -u 1000 kumbukumbu && \
    mkdir -p /app /data && \
    chown -R kumbukumbu:kumbukumbu /app /data

WORKDIR /app

# Copy Python runtime from builder
COPY --from=python-builder /usr/local/lib/python${PYTHON_VERSION}/site-packages /usr/local/lib/python${PYTHON_VERSION}/site-packages
COPY --from=python-builder /usr/local/bin /usr/local/bin

# Copy Rust binaries from builder
# Binary names must match [[bin]] name in each crate's Cargo.toml:
#   rust/server/Cargo.toml → kumbukumbu-rag-server
#   rust/cli/Cargo.toml    → kumbukumbu-rag
COPY --from=rust-builder /workspace/rust/target/release/kumbukumbu-rag-server /usr/local/bin/
COPY --from=rust-builder /workspace/rust/target/release/kumbukumbu-rag /usr/local/bin/

# ONNX Runtime dylib + local reranker model. The provider defaults to the
# baked local cross-encoder so paid rerank presets work with zero config;
# override with KUMBUKUMBU_RAG_RERANK_PROVIDER=remote|disabled.
COPY --from=onnx-assets /assets/lib/ /usr/local/lib/
COPY --from=onnx-assets --chown=kumbukumbu:kumbukumbu /assets/models/ /app/models/
ENV ORT_DYLIB_PATH=/usr/local/lib/libonnxruntime.so \
    KUMBUKUMBU_RAG_RERANK_PROVIDER=local \
    KUMBUKUMBU_RAG_RERANK_MODEL_DIR=/app/models/reranker \
    KUMBUKUMBU_RAG_EMBEDDING_MODEL_PATH=/app/models/embedding \
    KUMBUKUMBU_RAG_EMBEDDING_MAX_SEQ_LENGTH=128

# What the image redistributes, and under which licence. The code itself is in
# the wheel and the two binaries: nothing else of the repository goes in.
COPY LICENSE NOTICE docker/THIRD-PARTY.md /usr/share/doc/kumbukumbu-rag/
COPY --from=onnx-assets /assets/licenses/ /usr/share/doc/kumbukumbu-rag/
COPY migrations ./migrations

# Create necessary directories
RUN mkdir -p /app/data /app/logs && \
    chown -R kumbukumbu:kumbukumbu /app/data /app/logs

LABEL org.opencontainers.image.title="kumbukumbu-rag" \
      org.opencontainers.image.description="Retrieval-augmented generation server, CLI and Python package" \
      org.opencontainers.image.source="https://github.com/kionowo/kumbukumbu-rag" \
      org.opencontainers.image.vendor="Kionowo" \
      org.opencontainers.image.licenses="Apache-2.0"

USER kumbukumbu

EXPOSE 8000 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health').read()" || exit 1

CMD ["kumbukumbu-rag-server"]
