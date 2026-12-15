"""Lesson 09 (professional): golden-set evaluation — exact-match + keyword recall scorer.

Run: PYTHONPATH=. python -m lessons.09_evaluation
Gates CI: score below threshold fails (see projects/production_rag/eval.py).
"""
GOLDEN = [
    {"question": "What colour is the sky?", "must_contain": ["blue"]},
    {"question": "How many days in February (non-leap)?", "must_contain": ["28"]},
    {"question": "Capital of France?", "must_contain": ["paris"]},
]


def score_answer(answer: str, must_contain: list[str]) -> float:
    if not must_contain:
        return 1.0
    low = answer.lower()
    return sum(1 for kw in must_contain if kw.lower() in low) / len(must_contain)


def evaluate(answers: dict[str, str], golden=GOLDEN, threshold=0.99) -> dict:
    scores = {g["question"]: score_answer(answers.get(g["question"], ""), g["must_contain"]) for g in golden}
    mean = sum(scores.values()) / len(scores) if scores else 0.0
    return {"scores": scores, "mean": round(mean, 4), "passed": mean >= threshold}


def main():
    answers = {
        "What colour is the sky?": "The sky appears blue due to Rayleigh scattering.",
        "How many days in February (non-leap)?": "28 days.",
        "Capital of France?": "Paris.",
    }
    print(evaluate(answers))


if __name__ == "__main__":
    main()
