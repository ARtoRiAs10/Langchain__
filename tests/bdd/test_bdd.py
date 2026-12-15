"""BDD scenarios mirroring tests/bdd/langchain.feature."""
import pytest
from pytest_bdd import given, scenario, then, when


@pytest.fixture()
def state():
    return {}


@scenario("langchain.feature", "Prompt lesson produces a greeting")
def test_greeting(): pass


@scenario("langchain.feature", "Production RAG passes its evaluation gate")
def test_rag_gate(): pass


@given("a fake chat model with a canned reply")
def given_fake(state):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    state["llm"] = FakeListChatModel(responses=["canned hello"])


@given("the bundled corpus and golden questions")
def given_corpus(state):
    from projects.production_rag.corpus import CORPUS, GOLDEN_QA

    state["corpus"], state["golden"] = CORPUS, GOLDEN_QA


@when("I invoke the greeting chain")
def when_greeting(state):
    import importlib.util
    from pathlib import Path


    p = Path(__file__).resolve().parents[2] / "lessons" / "01_prompts.py"
    spec = importlib.util.spec_from_file_location("l01bdd", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    from langchain_core.output_parsers import StrOutputParser as SOP

    state["out"] = (mod.build_greeting_chain(state["llm"]) | SOP()).invoke({"name": "A", "style": "warm", "topic": "x"})


@when("I run the evaluation")
def when_eval(state):
    from projects.production_rag.eval import main as eval_main

    state["code"] = eval_main()


@then("I receive the canned reply")
def then_canned(state):
    assert state["out"] == "canned hello"


@then("hit@3 and answer pass rates are 6 of 6")
def then_gate(state):
    assert state["code"] == 0
