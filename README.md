# Network Docs RAG - simple guide

This is your own private search brain for network documents. It lives on this server. It answers from YOUR documents and shows citations like [1] with the document name and page.

## The 3 simple steps

1. Put PDFs in the right folder, for example data/docs/cisco/ios-xe/17.9/ or data/docs/juniper/junos/ or data/docs/nokia/sr-os/. You can make product and version folders like that.

2. Open http://<server-ip>:8765 and click "Ingest data/docs folder". Or upload files in the web page and pick vendor, product and version.

3. Type a question, pick Troubleshooting, and click Ask. Read the answer and click the sources to see the exact text it used.

## Diagnose in 3 simple steps

1. Open http://<server-ip>:8765 and find the Diagnose box.

2. Paste show output or syslog lines, for example the output of a BGP summary command. Secrets are hidden before any AI call and the pasted text is not stored.

3. Click Diagnose. You get the matched symptom, likely causes ranked, checks in order, and citations. If it matches nothing in your docs, it says so plainly.

## Where to put files

- data/docs/cisco/ for Cisco, subfolders like ios-xe/17.9/ are product/version
- data/docs/juniper/ for Juniper
- data/docs/nokia/ for Nokia
- data/docs/arista/, data/docs/fortinet/, data/docs/paloalto/, data/docs/rfc/, data/docs/runbooks/

Supported files: PDF, TXT, MD, LOG, CFG, CONF, JSON, YAML, CSV, HTML, DOCX. PDF needs pdftotext (poppler-utils), which is present on this server.

Three SAMPLE notes are already loaded so you can test at once. They are clearly marked SAMPLE. Replace them with real vendor PDFs later and ingest again.

## How to start it

```bash
cd ~/network-docs-rag
./run.sh
```

Then open http://<server-ip>:8765 from your LAN.

It also runs as a user service if enabled:

```bash
systemctl --user status network-docs-rag
systemctl --user restart network-docs-rag
journalctl --user -u network-docs-rag -f
```

## Safety

LAN-only. There is NO login. Do NOT expose port 8765 to the internet. Anyone on your LAN who can open the page can read, upload and delete documents in the library.

## The local AI model

- Answer model: qwen2.5:3b through Ollama at http://127.0.0.1:11434
- Embedding model: nomic-embed-text, for meaning-based search
- Search is hybrid: keyword search (SQLite FTS5) plus meaning search (embeddings), merged together.
- If Ollama is off, answers still work in extractive mode and the page labels the mode as llm or extractive.
- Everything stays local. After the models are downloaded, it works offline.

Change the model by editing run.sh or the service, for example OLLAMA_MODEL=llama3.2:3b after pulling that model with: ollama pull llama3.2:3b

Settings: OLLAMA_HOST, OLLAMA_MODEL, EMBED_MODEL. Optional other LLM: LLM_BASE_URL, LLM_MODEL, LLM_API_KEY.

## Command line

```bash
cd ~/network-docs-rag
python3 app.py ingest data/docs
python3 app.py ingest data/docs/cisco/ios-xe/17.9/guide.pdf --vendor cisco --product ios-xe --version 17.9
python3 app.py ask "Cisco BGP neighbor stuck in Active, what do I check?" --mode troubleshooting
python3 app.py search "show ip bgp summary"
python3 app.py diagnose samples/sample-cisco-bgp-evidence.txt --vendor cisco
python3 app.py list
python3 app.py stats
python3 app.py embed-missing
python3 app.py build-graph
python3 app.py graph-stats
python3 app.py serve --host 0.0.0.0 --port 8765
```

embed-missing fills in meaning-search vectors for chunks added while Ollama was off. build-graph rebuilds the symptom/cause/check graph from your documents; every graph link points back to a document chunk.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## Files

- app.py - the whole app
- data/docs/ - your documents
- data/rag.db - the search database, created by ingest
- samples/ - sample evidence for Diagnose
- tests/ - tests


## Qdrant vector database

Qdrant stores meaning-search vectors. It runs in Docker, local-only on 127.0.0.1:6333, and is NOT exposed on your LAN. The web UI port 8765 is the only LAN-facing port. Data lives in data/qdrant/.

```bash
docker compose up -d
docker compose ps
docker compose down
curl http://127.0.0.1:6333/collections
python3 app.py sync-qdrant
python3 app.py sync-qdrant --recreate
```

Search is hybrid: SQLite FTS5 keyword search plus Qdrant vector search, merged with reciprocal rank fusion. Vendor, product and version filters apply in both. If Qdrant is down, search falls back to FTS5 plus SQLite-stored vectors and labels the mode fts-fallback; when Qdrant answers it labels hybrid-qdrant. Settings: QDRANT_URL and QDRANT_COLLECTION.

## Feedback and the RL gym

Ask and Diagnose have Helpful / Not helpful / Cause confirmed / Resolved buttons. Feedback is stored in SQLite with state features and ranked causes, no raw evidence, secrets redacted. This is training fuel.

```bash
python3 app.py gym train --episodes 2000
python3 app.py gym eval
python3 app.py gym report
python3 app.py gym promote v1
python3 app.py gym rollback
python3 app.py feedback-stats
```

The gym in gym/ uses synthetic fault scenarios only (Cisco, Juniper, Nokia). A contextual bandit learns to re-rank candidate causes and checks. It can never invent a cause or command and never touches a device. A trained policy starts in shadow mode: Diagnose shows the baseline ranking and the policy ranking as shadow only. Promotion needs beating the baseline on held-out scenarios plus the explicit promote command. Rollback returns to baseline. Policy files are versioned JSON in data/policies/.

Honest limit: gym evidence is simulated, so gym scores are not real-device proof. If real lab protocols are tested later, packet capture plus a capture log are required. A future containerlab adapter can replace synthetic evidence through the same environment interface.

## Graph and Diagnose privacy

The graph is built only from your ingested documents. Every node and edge has a provenance chunk, so causes and checks trace back to a document and page. Rebuild it with python3 app.py build-graph after adding documents (ingest also rebuilds it).

Diagnose does not store pasted evidence by default. Passwords, community strings, keys and tokens are masked as *** before any LLM call.


## Quality pack (reranker, chunker v2, golden eval)

Retrieval is two-stage: hybrid FTS5+Qdrant returns about 30 candidates, vendor/protocol are auto-detected from the query when the filter is All (for example "juniper ospf" isolates to Juniper OSPF), then a reranker selects the top results. The default reranker mode is `hybrid-mmr` (vector/FTS score + lexical BM25-style overlap + exact phrase/heading/vendor/protocol/state matches + MMR diversity that suppresses near-duplicate chunks and repeated doc+page citations). This host has Python 3.14 with no sentence-transformers/onnxruntime/torch installed, so no cross-encoder is bundled; set `RERANKER_MODE=cross-encoder` (optionally `RERANKER_MODEL=...`, cached under `data/models`) after installing sentence-transformers to swap one in. API/UI label the reranker mode, detected vendor/protocol, and any retrieval fallback reason (for example orphan Qdrant points or Qdrant unavailable, with sqlite-semantic fallback). `sync-qdrant` reconciles exactly: it upserts embedded chunks and deletes orphan points, so Qdrant points equal embedded chunks; re-ingesting a document deletes its old points first.

Chunker v2 is heading-aware, preserves page and heading path (chapter > heading), keeps command/config/table blocks intact at line boundaries, tags `chunk_type` (`prose`/`command`/`config`/`table`), targets roughly 800-1400 characters, and applies overlap only to prose. Re-ingest with `python3 app.py ingest data/docs`, then `python3 app.py embed-missing`, `python3 app.py sync-qdrant`, and `python3 app.py build-graph`.

Golden-question eval: `python3 app.py eval` (add `--json` for machine output, `--llm` to also run LLM answers; retrieval/citation checks run without the LLM). Questions live in `eval/golden.json`; add entries with `id`, `question`, `vendor`, `expected_title`, `expected_pages`, `page_tolerance`, `keywords`, and optional `forbid_vendors`, `forbid_terms`, `expect_not_found`. Verify expected pages against the source document before adding a question. Baseline and after-quality results are in `eval/baseline-before.json` and `eval/after-quality.json`.
## Agentic upgrade + RL Gym dashboard
Patterns only (no code cloned/copied/run from any external course repo); implemented in this app.py with stdlib + existing deps. No OpenSearch/Airflow/Langfuse/Redis/Postgres/LangGraph.
```text
question -> guardrail (in-scope? vendor/protocol, score)
  -> cache lookup (question hash + vendor + mode + library_version, TTL 3600s)
  -> retrieve hybrid ~30 -> grade documents (deterministic; drop weak)
  -> relevant < 3? rewrite query (deterministic synonyms) -> retrieve again (max 2 attempts)
  -> generate cited answer from graded chunks only -> citation validation -> honest fallback
```
- `POST /api/agentic-ask` {question,vendor,product,version,mode}: returns reasoning_steps, guardrail_score, retrieval_attempts, rewritten_query, relevant/graded count, retrieval/reranker/mode/model labels, citations (doc+page), cache_hit, latency_ms. `/api/ask` unchanged. UI: Agentic toggle + reasoning display.
- Cache: SQLite `agentic_cache`, key = hash(question, vendor, mode, library_version), TTL `AGENTIC_CACHE_TTL` (default 3600s). library_version = stored counter + document fingerprint; bumped (and cache cleared) on ingest/upload/delete/watch-ingest.
- Tracing: SQLite `agentic_traces` per request (ts, question hash only, vendor/protocol, retrieval mode, attempts, relevant, model, latency_ms, citation_valid, cache_hit, fallback, not_found).
- `GET /api/health`: DB, Qdrant points/status, Ollama reachable/model, embedding model, docs/chunks, cache. `GET /api/metrics`: request count, p50/p95 latency, fallback/not-found/cache-hit rates, cache hits/misses.
- Ingestion watch (one pass): `python3 app.py watch-ingest` scans data/docs, hash-compares, ingests only new/changed, rebuilds graph, bumps library version, logs JSON run. Optional systemd timer (NOT enabled; enable only with user approval):
  `~/.config/systemd/user/network-docs-rag-watch.service` ExecStart=/usr/bin/python3 ~/network-docs-rag/app.py watch-ingest; `.timer` OnUnitActiveSec=15min, then `systemctl --user enable --now network-docs-rag-watch.timer` (manual approval step).
- RL Gym: `GET /api/rl/stats` (real policy/scenario/feedback data only) + UI RL Gym panel (inline canvas, no CDN): KPI tiles, baseline-vs-bandit checks per held-out scenario, training-checkpoint line chart, scenario table. Policy remains SHADOW/not promoted; RL only re-ranks documented causes, never invents commands, not promoted without human approval.
- RL history honesty: original training stored no per-episode history, so training was deterministically re-run (seed 42, 2000 episodes) recording checkpoints every 100 episodes into policy-v1 `training_history`; weights verified identical, behaviour unchanged, not promoted.
- Streaming: deferred (not implemented) to avoid breaking the existing Ollama/UI flow.
- Honest limits: grading/rewrite are deterministic (not LLM); qwen2.5:3b generation is still weak, so citation validation + extractive/honest fallback matter; guardrail is keyword/protocol based and can miss paraphrases.
- Replication: backup app.py/tests, implement guardrail/grade/rewrite + cache/trace tables + health/metrics/rl_stats/watch_ingest in app.py, add routes + UI toggle/panel, add tests, run `python3 -m unittest discover -s tests` and `python3 app.py eval`, restart only network-docs-rag.service, verify live APIs.

## Step-by-step checklist (new machine)

1. Install Python 3, Docker (for Qdrant), and Ollama. Pull the models: `ollama pull qwen2.5:3b` and `ollama pull nomic-embed-text`.
2. Clone this repo and enter it: `git clone https://github.com/singhdeepaks2293/network-docs-rag.git && cd network-docs-rag`.
3. Start Qdrant: `docker compose up -d` (or `./run.sh`, which starts Qdrant and the app).
4. Start the app: `python3 app.py serve --port 8765`. Expected: it prints a listening URL on port 8765.
5. Open `http://localhost:8765` on the same machine, or `http://<server-ip>:8765` from another machine on your network. Replace `<server-ip>` with your server address; never publish a real LAN address in docs.
6. Put your own vendor PDFs in `data/docs/` (this folder is git-ignored and is not in the repo), then ingest: `python3 app.py ingest data/docs`.
7. Ask a question in the UI, or: `curl -s http://localhost:8765/api/ask -H "Content-Type: application/json" -d "{\"question\":\"How do I configure OSPF?\"}"`. Expected: an answer with citations (document + page), or an honest not-found fallback.
8. Diagnose: `curl -s http://localhost:8765/api/health` and `curl -s http://localhost:8765/api/metrics`. Check Qdrant on port 6333 and Ollama on port 11434 if health is not ok.
9. Agentic mode: use the Agentic toggle in the UI or `POST /api/agentic-ask`. It grades retrieved chunks, may rewrite the query (max 2 attempts), and validates citations before answering.
10. RL dashboard: open the RL Gym panel in the UI or `GET /api/rl/stats`. The RL policy is SHADOW / not promoted; it only re-ranks documented causes and never invents commands.
11. Verify your checkout: `python3 -m unittest discover -s tests` (27 tests) and `python3 app.py eval`.

## What is NOT in this repo

No PDFs, no `data/docs`, no databases, no Qdrant storage, no backups, no secrets, no training JSONL, and no model weights. Fine-tuning scripts, dataset cards, and LoRA adapter weights are in the companion repo: https://github.com/singhdeepaks2293/network-docs-llm . To use a tuned model here, create it in Ollama (see that repo) and start this app with `OLLAMA_MODEL=<your-ollama-model> python3 app.py serve --port 8765`. The default remains the base `qwen2.5:3b`; tuned models did not beat it on citations / out-of-scope handling in A/B testing.
