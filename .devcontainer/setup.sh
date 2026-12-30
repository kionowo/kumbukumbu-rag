#!/bin/bash
set -e

echo "⚙️  Setting up development environment..."

cd /workspace

# Wait for Qdrant to be ready (with timeout)
echo "⏳ Waiting for Qdrant vector database..."
MAX_ATTEMPTS=30
ATTEMPT=0
while [ $ATTEMPT -lt $MAX_ATTEMPTS ]; do
    if curl -s -f http://qdrant:6333/health >/dev/null 2>&1; then
        echo "✅ Qdrant is ready!"
        break
    fi
    ATTEMPT=$((ATTEMPT + 1))
    if [ $ATTEMPT -lt $MAX_ATTEMPTS ]; then
        echo "   Attempt $ATTEMPT/$MAX_ATTEMPTS - retrying in 1s..."
        sleep 1
    fi
done

if [ $ATTEMPT -eq $MAX_ATTEMPTS ]; then
    echo "⚠️  Qdrant failed to become ready, continuing anyway (may affect tests)"
fi

# Install Python dependencies
echo "📚 Installing Python dependencies..."
pip install --upgrade --quiet pip
pip install -e . --quiet
pip install -e .[dev] --quiet 2>&1 | tail -5 || echo "Some packages may have warnings"

# Build Rust bindings
echo "🦀 Building Rust-Python bindings..."
maturin develop --release 2>&1 | tail -10 || {
    echo "⚠️  Maturin build had warnings, but continuing..."
}

echo ""
echo "✅ Development environment setup complete!"
echo ""
echo "Available commands:"
echo "  make test-all      - Run all tests (Python + Rust)"
echo "  make test-python   - Run Python tests with coverage"
echo "  make test-rust     - Run Rust tests"
echo "  make lint          - Run linters (ruff, clippy)"
echo "  make format        - Format code (black, rustfmt)"
echo ""
