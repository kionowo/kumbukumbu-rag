#!/usr/bin/env bash
# Builds and tests one image per supported Python, for this machine's
# architecture: NAME:VERSION-py3.12-amd64, or -arm64, and so on.
# Usage: scripts/build_images.sh NAME VERSION
set -euo pipefail

name=$1
version=$2
revision=$(git rev-parse HEAD)
arch=$(docker version --format '{{.Server.Arch}}')

for python in 3.12 3.13 3.14; do
  image="$name:$version-py$python-$arch"
  docker build --build-arg "PYTHON_VERSION=$python" \
    --label "org.opencontainers.image.version=$version" \
    --label "org.opencontainers.image.revision=$revision" \
    -t "$image" .
  scripts/test_image.sh "$image" "$python"
  # `docker images` counts an image twice or once depending on its storage.
  echo "$image: $(docker run --rm --user root "$image" du -sxh / 2>/dev/null | cut -f1) on disk"
done
