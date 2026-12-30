#!/usr/bin/env bash
# Runs an image and checks its Python, its bindings and a semantic search.
# Usage: scripts/test_image.sh IMAGE PYTHON_VERSION
set -euo pipefail

image=$1
version=$2

docker run --rm "$image" python -c "
import sys, kumbukumbu_rag as k
assert sys.version.startswith('$version.'), sys.version
assert k.__rust_version__, 'no compiled extension'
"

docker run --rm "$image" sh -c 'cd /usr/share/doc/kumbukumbu-rag \
  && test -s LICENSE && test -s NOTICE && test -s THIRD-PARTY.md \
  && test -s onnxruntime/LICENSE && test -s onnxruntime/ThirdPartyNotices.txt \
  && test ! -e /app/rust && test ! -e /app/.github && kumbukumbu-rag --version >/dev/null'

id=$(docker run -d -p 127.0.0.1::8000 -e KUMBUKUMBU_RAG_API_KEY=test \
  -e KUMBUKUMBU_RAG_TRUSTED_GATEWAY=1 "$image")
trap 'docker rm -f "$id" >/dev/null' EXIT
url="http://$(docker port "$id" 8000/tcp | head -1)"
curl -fsS --retry 30 --retry-delay 2 --retry-all-errors -o /dev/null "$url/health" \
  || { docker logs "$id"; exit 1; }

post() {
  curl -fsS -X POST "$url/$1" -H 'content-type: application/json' -H 'x-api-key: test' -d "$2"
}
post ingest '{"documents":[{"id":"bread","text":"Bread is baked in an oven"},{"id":"rust","text":"The compiler checks memory safety"}],"chunk_size":256,"overlap":0}' >/dev/null
# In French, with no word in common: only the embedding model can match it.
post search '{"query":"comment cuire une miche","k":1}' | python3 -c "
import json, sys
found = json.load(sys.stdin)['results']
assert found and found[0]['id'] == 'bread', found
"
echo "$image: Python $version, bindings and semantic search work"
