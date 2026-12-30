#!/bin/bash
set -e

echo "🚀 Initializing Kumbukumbu RAG development container..."

# Update package lists
echo "📦 Updating package lists..."
apt-get update

# Install additional build tools if not already present
echo "🔨 Ensuring build tools are installed..."
apt-get install -y --no-install-recommends \
  build-essential \
  curl \
  gcc \
  g++ \
  git \
  libssl-dev \
  pkg-config \
  2>&1 | grep -v "already the newest version" || true

# Upgrade pip/setuptools/wheel
echo "🐍 Upgrading Python toolchain..."
pip install --upgrade --quiet pip setuptools wheel maturin

echo "✅ Container initialization complete!"
