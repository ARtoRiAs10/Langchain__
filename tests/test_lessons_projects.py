"use strict-less python tests for lessons + projects (offline fakes only)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(lesson_file, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "lessons" / lesson_file)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_lesson01_greeting_chain():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.output_parsers import StrOutputParser

    m = load("01_prompts.py", "l01")
    chain = m.build_greeting_chain(FakeListChatModel(responses=["hi Ada"])) | StrOutputParser()
    assert chain.invoke({"name": "Ada", "style": "warm", "topic": "x"}) == "hi Ada"
    assert "happy" in m.fewshot_example().format(input="happy")


def test_lesson02_parallel_and_fallback():
    m = load("02_lcel_chains.py", "l02")
    stats = m.build_parallel_stats().invoke({"text": "one two"})
    assert stats == {"words": 2, "chars": 7, "upper": "ONE TWO"}


def test_lesson03_structured_parser():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    m = load("03_output_parsers.py", "l03")
    out = m.build_sentiment_chain(FakeListChatModel(responses=['{"label": "negative", "confidence": 0.8}'])).invoke({"text": "awful"})
    assert out.label == "negative" and out.confidence == 0.8


def test_lesson04_memory_remembers_name():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    m = load("04_memory.py", "l04")
    chat = m.build_chat(FakeListChatModel(responses=["hi", "Ada"]))
    cfg = {"configurable": {"session_id": "t1"}}
    chat.invoke({"input": "My name is Ada"}, cfg)
    assert "Ada" in str(chat.invoke({"input": "name?"}, cfg))


def test_lesson05_tools_dispatch():
    m = load("05_tools.py", "l05")
    assert m.dispatch([{"name": "word_count", "args": {"text": "a b c"}}]) == ["3"]


def test_lesson06_chunking_and_retrieval():
    m = load("06_rag.py", "l06")
    chunks = m.chunk_text("abcdefghij" * 5, chunk_size=20, overlap=5)
    assert len(chunks) >= 3 and all(len(c) <= 20 for c in chunks)
    r = m.TfidfRetriever(docs=m.SAMPLE_DOCS, k=1)
    hits = r.invoke("How do plants make food from sunlight?")
    assert "Photosynthesis" in hits[0].page_content


def test_lesson09_evaluator_gate():
    m = load("09_evaluation.py", "l09")
    good = {g["question"]: " ".join(g["must_contain"]) for g in m.GOLDEN}
    assert m.evaluate(good)["passed"] is True
    assert m.evaluate({})["passed"] is False


def test_lesson10_graph_runs_to_end():
    m = load("10_langgraph_intro.py", "l10")
    out = m.build_demo_graph().run({"question": "hi"}, start="retrieve")
    assert out["answer"].endswith("(refined)") and out["steps"] == 3


def test_basic_qa_project_offline():
    from projects.basic_qa.app import build_qa_chain

    assert "Photosynthesis" in build_qa_chain().invoke({"question": "What is photosynthesis?"})


def test_production_rag_api_and_eval_gate():
    from fastapi.testclient import TestClient

    from projects.production_rag.api import app
    from projects.production_rag.eval import main as eval_main

    c = TestClient(app)
    assert c.get("/health").json()["docs"] == 6
    r = c.post("/query", json={"question": "What produces ATP in the cell?"})
    assert r.status_code == 200 and r.json()["citations"]
    assert c.post("/query", json={"question": ""}).status_code == 422
    assert eval_main() == 0  # golden gate: hit@3 and answers 6/6


def test_lesson07_structured_extraction():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    m = load("07_structured_output.py", "l07")
    out = m.build_extractor(FakeListChatModel(responses=['{"name": "Ada", "age": 36, "occupation": "programmer"}'])).invoke({"text": "Ada, 36, programmer"})
    assert out.name == "Ada" and set(m.extract_schema()["properties"]) == {"name", "age", "occupation"}


def test_lesson08_batch_and_stream():
    import asyncio

    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    m = load("08_streaming_batch.py", "l08")
    chain = m.build_chain(FakeListChatModel(responses=["one", "two", "three"]))
    assert chain.batch([{"topic": "a"}, {"topic": "b"}]) == ["one", "two"]

    async def _collect():
        return [c async for c in chain.astream({"topic": "x"})]

    assert asyncio.run(_collect())
