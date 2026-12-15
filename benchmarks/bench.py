"""Benchmarks — production RAG retrieval latency + golden hit@3.
Run: PYTHONPATH=. python benchmarks/bench.py"""
import sys
import timeit
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from projects.production_rag.corpus import CORPUS, GOLDEN_QA
from projects.production_rag.rag import answer, make_service

service = make_service(CORPUS, k=3)
questions = [g["question"] for g in GOLDEN_QA]
n = 200
dt = timeit.timeit(lambda: answer(service, questions[0]), number=n)
print(f"rag_answer(extractive, 6 docs): {dt:.3f}s/{n} ({dt/n*1000:.2f} ms/query)")
hits = 0
for qa in GOLDEN_QA:
    r = answer(service, qa["question"])
    text = " ".join(c["snippet"].lower() for c in r["citations"])
    hits += any(kw in text for kw in qa["must_contain_any"])
print(f"golden hit@3: {hits}/{len(GOLDEN_QA)}")
