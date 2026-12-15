# Langchain__ — basic → advanced lessons + 2 projects

A LangChain practice repo in three layers: **10 runnable lessons** (prompts → LCEL → parsers → memory → tools → RAG → structured output → streaming → evaluation → LangGraph-style graphs), a **basic QA project**, and a **production-grade RAG service** with a golden-set eval gate. Everything runs offline with fake LLMs by default; live mode uses a free-tier OpenRouter model.

## Lessons (basic → advanced)
| # | Lesson | Level | Run |
|---|---|---|---|
| 01 | `lessons/01_prompts.py` | basic | templates, few-shot |
| 02 | `lessons/02_lcel_chains.py` | basic | pipe/parallel/fallbacks |
| 03 | `lessons/03_output_parsers.py` | basic→intermediate | Str/JSON/Pydantic parsers |
| 04 | `lessons/04_memory.py` | intermediate | message history (→ LangGraph note) |
| 05 | `lessons/05_tools.py` | intermediate | @tool + dispatch loop |
| 06 | `lessons/06_rag.py` | advanced | chunking + TF-IDF retriever |
| 07 | `lessons/07_structured_output.py` | advanced | Pydantic extraction |
| 08 | `lessons/08_streaming_batch.py` | advanced | stream/batch/async |
| 09 | `lessons/09_evaluation.py` | professional | golden-set scorer/gate |
| 10 | `lessons/10_langgraph_intro.py` | advanced | state-graph runner (mini-LangGraph) |

## Projects
- **Basic** (`projects/basic_qa/`): LCEL QA CLI. `PYTHONPATH=. python -m projects.basic_qa.app "What is photosynthesis?"` (offline fake; `--llm openrouter` for live free model).
- **Production** (`projects/production_rag/`): FastAPI RAG — chunked corpus, LangChain `BaseRetriever`, cited answers, extractive offline mode, golden eval gate (`python -m projects.production_rag.eval`, exit 1 on regression), Dockerfile.

## Tests & benchmarks
```bash
ruff check . && PYTHONPATH=. python -m pytest -q   # 14 tests
PYTHONPATH=. python benchmarks/bench.py
```

## Benchmark results (measured — [BENCHMARKS.md](BENCHMARKS.md))
| Metric | Result |
|---|---|
| RAG query latency (extractive, 6 docs) | **7.99 ms/query** |
| Golden hit@3 / answer pass | **6/6 / 6/6** (CI gate) |
| Lessons runnable offline | **10/10** |

## What improved — X improved Y by doing Z
| X (before) | Improved Y (after) | By doing Z |
|---|---|---|
| Empty repo | Full basic→advanced curriculum + 2 projects | 10 offline-runnable lessons with fake LLMs + basic QA + production RAG service |
| RAG claims without evidence | Measured retrieval quality | Golden-set eval gate (hit@3 must stay 6/6) wired into CI + bench script |
| Live-API lock-in for learning | Deterministic offline practice | `FakeListChatModel` everywhere in lessons/tests; OpenRouter free model behind a flag |
| Deprecated memory API taught blindly | Honest API guidance | Lesson 04 notes the LangChain 1.x deprecation → LangGraph persistence (lesson 10) |

## Architecture
```mermaid
flowchart LR
  L["lessons 01-10<br/>offline fakes"] --> BQ["projects/basic_qa<br/>LCEL chain CLI"]
  L06["lesson 06 retriever"] --> PR["projects/production_rag<br/>FastAPI · citations · eval gate"]
  EVAL["golden eval (CI gate)"] -.-> PR
```

## Deployment
Production RAG ships a Dockerfile (non-root, `/health`): `docker build -f projects/production_rag/Dockerfile -t langchain-rag .` → any container host on :8000. Lessons/projects run locally with `pip install -e .`. For real RAG at scale: swap the TF-IDF retriever for a vector store (same interface), add auth/rate-limiting at the gateway.

## Docs & license
[AUDIT.md](AUDIT.md) · [BENCHMARKS.md](BENCHMARKS.md) · [SECURITY.md](SECURITY.md) (OWASP + prompt-injection notes) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)
License: **GPL-3.0-or-later** (see [LICENSE](LICENSE)).
