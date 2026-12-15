"""Retrieval + answer evaluation gate (lesson 09 applied).

Run: PYTHONPATH=. python -m projects.production_rag.eval
Exit code 1 if hit@3 < 1.0 or answer-pass-rate < threshold — suitable for CI.
"""

from .corpus import CORPUS, GOLDEN_QA
from .rag import answer, make_service


def main(argv=None):
    service = make_service(CORPUS, k=3)
    hits, passes = 0, 0
    for qa in GOLDEN_QA:
        result = answer(service, qa["question"])
        top_texts = " ".join(c["snippet"].lower() for c in result["citations"])
        hit = any(kw in top_texts for kw in qa["must_contain_any"])
        passed = any(kw in result["answer"].lower() for kw in qa["must_contain_any"])
        hits += hit; passes += passed
        print(f"{'PASS' if passed else 'FAIL'} hit@3={hit} :: {qa['question']}")
    n = len(GOLDEN_QA)
    print(f"hit@3={hits}/{n} answer_pass={passes}/{n}")
    return 0 if (hits == n and passes == n) else 1


if __name__ == "__main__":
    raise SystemExit(main())
