# CLAUDE.md

Guidance for AI coding agents working in this repository.

## What this is
Local-first RAG over network vendor documentation: single-file Python app (app.py), SQLite, Qdrant, Ollama (qwen2.5:3b default). UI/API on port 8765.

## Rules
- Never commit PDFs, data/docs, databases, Qdrant storage, backups, secrets, training JSONL, model weights, .venv, or caches. See .gitignore.
- Never put LAN IP addresses, account names, tokens, or passwords in code, docs, or commits. Use <server-ip> as a placeholder.
- Training scripts, dataset cards, and LoRA adapter weights live in the companion repo network-docs-llm, not here.
- Keep the app dependency-light (stdlib first). Do not add heavy frameworks without a clear need.
- Answers must stay citation-grounded: if retrieval finds nothing relevant, say so instead of inventing commands.
- RL policy stays SHADOW / not promoted without explicit human approval. RL only re-ranks documented causes.

## Verify before committing
python3 -m unittest discover -s tests
python3 app.py eval

## Key paths
- app.py - application, CLI, API, UI
- eval/ - golden questions and eval results
- gym/ - RL gym scenarios
- tests/ - unit tests
- run.sh, docker-compose.yml - run helpers (Qdrant)
