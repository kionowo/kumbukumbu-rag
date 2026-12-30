#!/bin/bash
# Post-creation setup script for DevContainer
# This runs after the container is created to set up the development environment

set -e

echo "🚀 Setting up Kumbukumbu RAG development environment..."

# Update package lists
echo "📦 Updating package lists..."
apt-get update -qq

# Install additional development tools
echo "🛠️  Installing development tools..."
apt-get install -y -qq \
    build-essential \
    curl \
    git \
    wget \
    ca-certificates \
    gnupg \
    lsb-release \
    software-properties-common

# Install Python development tools
echo "🐍 Setting up Python environment..."
pip install --upgrade -q pip setuptools wheel
pip install --upgrade -q \
    pytest \
    pytest-asyncio \
    pytest-cov \
    black \
    ruff \
    mypy \
    pytest-mock

# Install Rust development tools
echo "🦀 Setting up Rust environment..."
rustup update
cargo install --quiet cargo-watch cargo-edit cargo-fmt clippy 2>/dev/null || true

# Build Python bindings
echo "🔨 Building Python bindings..."
cd /workspace
if [ -f "rust/python/Cargo.toml" ]; then
    cd rust/python
    echo "  Building maturin package..."
    pip install --upgrade -q maturin
    maturin develop 2>/dev/null || echo "  ⚠️  Python bindings build attempted (may require full build on first run)"
    cd /workspace
fi

# Create necessary directories
echo "📁 Creating necessary directories..."
mkdir -p /workspace/data
mkdir -p /workspace/logs
mkdir -p /workspace/.cache/pip
mkdir -p /workspace/.cache/cargo

# Wait for services to be ready
echo "⏳ Waiting for services to be ready..."
max_attempts=30
attempt=0

# Check Qdrant
echo "  Checking Qdrant availability..."
while [ $attempt -lt $max_attempts ]; do
    if curl -s http://qdrant:6333/health > /dev/null 2>&1; then
        echo "  ✅ Qdrant is ready"
        break
    fi
    attempt=$((attempt + 1))
    if [ $attempt -lt $max_attempts ]; then
        echo "    Waiting... ($attempt/$max_attempts)"
        sleep 2
    fi
done

if [ $attempt -eq $max_attempts ]; then
    echo "  ⚠️  Qdrant not available yet (will be ready shortly)"
fi

# Set up git (if not already configured)
echo "📝 Configuring Git..."
if ! git config --global user.name > /dev/null 2>&1; then
    git config --global user.name "Kumbukumbu Developer" || true
    git config --global user.email "dev@kumbukumbu.local" || true
fi

# Create helpful aliases and functions
echo "✨ Setting up shell aliases and functions..."
cat >> ~/.zshrc << 'EOF'

# Kumbukumbu development aliases
alias kag-test='cd /workspace && make test-all'
alias kag-test-python='cd /workspace && make test-python'
alias kag-test-rust='cd /workspace && make test-rust'
alias kag-check='cd /workspace && make check'
alias kag-fmt='cd /workspace && make format'
alias kag-lint='cd /workspace && make lint'
alias kag-build='cd /workspace && make build-docker'
alias kag-up='cd /workspace && docker-compose -f docker-compose.dev.yml up -d'
alias kag-down='cd /workspace && docker-compose -f docker-compose.dev.yml down'

# Quick navigation
alias cdkag='cd /workspace'

# Helpful function to show available make targets
kag-help() {
    cd /workspace && make help
}

EOF

# Display welcome message
cat << 'EOF'

╔════════════════════════════════════════════════════════════════╗
║                                                                ║
║  🎉 Kumbukumbu RAG Development Environment Ready!             ║
║                                                                ║
║  Quick Start:                                                  ║
║                                                                ║
║  📚 View available commands:                                   ║
║     make help                                                  ║
║                                                                ║
║  🧪 Run tests:                                                 ║
║     make test-all        # Run all tests                       ║
║     make test-python     # Python tests only                   ║
║     make test-rust       # Rust tests only                     ║
║                                                                ║
║  🔍 Code quality:                                              ║
║     make lint            # Run linters                         ║
║     make typecheck       # Run type checker                    ║
║     make format          # Auto-format code                    ║
║                                                                ║
║  🐳 Services:                                                  ║
║     - RAG Server: http://localhost:8000                        ║
║     - Qdrant VectorDB: http://localhost:6333                   ║
║     - PostgreSQL: localhost:5432 (optional)                    ║
║                                                                ║
║  💡 Use shell aliases:                                         ║
║     kag-test             # Run all tests (alias)               ║
║     kag-check            # Check compilation (alias)           ║
║     kag-help             # Show make targets (alias)           ║
║                                                                ║
║  📖 Documentation:                                             ║
║     cat CONTRIBUTING.md                                  ║
║                                                                ║
╚════════════════════════════════════════════════════════════════╝

EOF

echo "✅ Development environment setup complete!"
