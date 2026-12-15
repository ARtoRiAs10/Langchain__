# AUDIT — Langchain__ (SKILL.md Phase 0; Module D: LLM app)

Detected: **empty repo** named *Langchain__* (practice) — built from the name per instructions: basic→advance lessons + one basic project + one production-grade project.

## What's here
- `lessons/01-10`: prompts/few-shot · LCEL chains+parallel+fallbacks · output parsers (Str/JSON/Pydantic) · memory (RunnableWithMessageHistory, with the 1.x deprecation → LangGraph note) · tools/@tool dispatch · RAG (chunking + TF-IDF BaseRetriever) · structured output · streaming/batch/async · golden-set evaluation · LangGraph-style state graph (dependency-free mini-runner; real `langgraph` is the production swap-in).
- `projects/basic_qa`: LCEL QA CLI — offline fake LLM by default, `--llm openrouter` for a free live model.
- `projects/production_rag`: FastAPI RAG service (chunked corpus → TF-IDF retriever → cited answers, extractive offline mode + optional LLM), golden-set eval gate in CI, Dockerfile.

## Design choices / honesty
- **Offline-first**: every lesson runs with `FakeListChatModel` — no API keys in CI, deterministic outputs. Live-model paths use free-tier OpenRouter (`openrouter/free`) via env key.
- **langchain-core only** (not the full `langchain` umbrella): the concepts taught live in core; version pinned by range, deprecations noted where the API moved (memory → LangGraph persistence).
- TF-IDF retriever is intentionally a teaching stand-in behind the real `BaseRetriever` interface — swap FAISS/Chroma bodies without changing callers.

Gates: ruff ✓ | pytest 14 ✓ | eval gate hit@3 6/6 ✓ | bench 7.99ms/query ✓
