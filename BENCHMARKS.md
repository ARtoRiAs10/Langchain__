# Benchmarks — Langchain__

Reproduce: `PYTHONPATH=. python benchmarks/bench.py` (offline extractive mode, TF-IDF over the 6-doc corpus).

| Metric | Result |
|---|---|
| RAG answer latency (retrieve+cite, extractive) | **7.99 ms/query** (200 queries) |
| Golden-set hit@3 (retrieval) | **6/6** |
| Golden-set answer pass | **6/6** (eval gate exits 0) |
| Tests | **14 passing** (lessons 01-10 covered, basic project, production API+eval, BDD) |

Before: empty repo — no lessons, no projects, nothing measurable.
Honest scope: TF-IDF over 6 toy documents is a teaching retriever, not a vector-search
benchmark; latency scales with corpus size (TF-IDF matrix multiply). The eval gate
(hit@3 == 100% required) is the production habit being taught, run in CI on every push.
