---
name: local-rag-memory
description: Stores and retrieves persistent architectural notes, schemas, and codebase snippets from Nicholas's local SQLite FTS5 RAG database (workspace_rag.db) via http://127.0.0.1:8765/.
---

# Local RAG Memory Skill (`local-rag-memory`)

## Endpoint & Console
- **Web Console URL:** `http://127.0.0.1:8765/`
- **Retrieve Endpoint:** `GET http://127.0.0.1:8765/api/search?q=<keywords>` (empty `q` returns most recent saved notes)
- **Store Endpoint:** `POST http://127.0.0.1:8765/api/write` with JSON `{"tag": "<topic>", "body": "<concise technical fact or decision>"}`
- **Reindex Repos:** `GET http://127.0.0.1:8765/api/reindex`

## When to Trigger
1. **Before answering questions about existing repo architecture, schemas, or prior build decisions:** Navigate to or query `http://127.0.0.1:8765/` to retrieve stored notes and FTS5 codebase matches so context never drifts.
2. **Whenever a major architectural decision, schema contract, or mod design is finalized:** Trigger a store action (`tag` + `body`) into `http://127.0.0.1:8765/` so future sessions inherit the exact state without re-explaining.
