#!/bin/sh
cd "$(dirname "$0")" || exit 1
export OLLAMA_HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"
export OLLAMA_MODEL="${OLLAMA_MODEL:-qwen2.5:3b}"
export EMBED_MODEL="${EMBED_MODEL:-nomic-embed-text}"
export QDRANT_URL="${QDRANT_URL:-http://127.0.0.1:6333}"
export QDRANT_COLLECTION="${QDRANT_COLLECTION:-network_docs}"
exec python3 app.py serve --host 0.0.0.0 --port "${PORT:-8765}"
