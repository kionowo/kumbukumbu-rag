#!/usr/bin/env bash
# Is the qdrant-client this server is built with still compatible with the
# latest Qdrant release? A Qdrant run as qdrant/qdrant:latest moves whenever it
# is redeployed, and can leave the client behind.
#
# Usage: qdrant-client-is-current.sh [repository root]   (default: this repo)
# Meant to run before a deployment.
# QDRANT_LATEST=1.21.0 skips the lookup (offline, or to test a release).
set -euo pipefail

root=${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
lock="$root/rust/Cargo.lock"
[ -f "$lock" ] || { echo "no $lock" >&2; exit 2; }

client=$(awk '/^name = "qdrant-client"$/{getline; gsub(/version = |"/, ""); print; exit}' "$lock")
[ -n "$client" ] || { echo "qdrant-client is not in $lock" >&2; exit 2; }

latest=${QDRANT_LATEST:-}
if [ -z "$latest" ]; then
  # The release Docker's `latest` follows; read-only, public, no credential.
  latest=$(curl -fsS --max-time 15 https://api.github.com/repos/qdrant/qdrant/releases/latest \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["tag_name"].lstrip("v"))') \
    || { echo "The latest Qdrant release could not be read (GitHub). Set QDRANT_LATEST=x.y.z to say it." >&2; exit 2; }
fi

IFS=. read -r cmaj cmin _ <<< "$client"
IFS=. read -r smaj smin _ <<< "$latest"
diff=$(( cmin > smin ? cmin - smin : smin - cmin ))
if [ "$cmaj" != "$smaj" ] || [ "$diff" -gt 1 ]; then
  cat >&2 <<EOF
qdrant-client $client is behind Qdrant $latest, which qdrant/qdrant:latest runs.
Qdrant supports a client and a server of the same major, minors at most one apart.
Raise it before deploying:
  rust/Cargo.toml                          qdrant-client = { version = "$latest", ... }
  rust/core/src/retrieval/vectorstore.rs   QDRANT_CLIENT_VERSION = "$latest"
then: cd rust && cargo update -p qdrant-client && cargo test --all
EOF
  exit 1
fi
echo "qdrant-client $client is compatible with Qdrant $latest (latest)"
