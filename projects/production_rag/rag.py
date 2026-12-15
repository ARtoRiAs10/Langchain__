"""Production-shaped RAG core: retrieve (LangChain BaseRetriever from lesson 06)
-> cite -> answer. Offline extractive mode by default; injected LLM optional."""
import importlib.util
from pathlib import Path

_LESSON06 = Path(__file__).resolve().parents[2] / "lessons" / "06_rag.py"


def _load_lesson06():
    spec = importlib.util.spec_from_file_location("lesson06_rag", _LESSON06)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_service(docs, llm=None, k=3):
    mod = _load_lesson06()
    return {"retriever": mod.TfidfRetriever(docs=docs, k=k), "llm": llm, "mod": mod}


def answer(service, question: str) -> dict:
    retriever, llm = service["retriever"], service["llm"]
    hits = retriever.invoke(question)
    citations = [{"source": d.metadata.get("source", "?"), "snippet": d.page_content[:200]}
                 for d in hits]
    if hits and llm is not None:
        chain = service["mod"].build_rag_chain(llm, retriever)
        text, mode = chain.invoke({"question": question}), "llm"
    elif hits:
        text, mode = hits[0].page_content, "extractive"
    else:
        text, mode = "No relevant context found in the corpus.", "extractive"
    return {"question": question, "answer": text, "mode": mode, "citations": citations}
