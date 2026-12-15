"""Lesson 06 (advanced): RAG — chunking + a LangChain BaseRetriever over TF-IDF.

Production-grade retrieval without a vector DB: deterministic, offline, testable.
Swap the retriever body for FAISS/Chroma in real deployments (same interface).

Run: PYTHONPATH=. python -m lessons.06_rag
"""
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 40) -> list[str]:
    if chunk_size <= 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be > overlap >= 0")
    chunks, i = [], 0
    while i < len(text):
        chunks.append(text[i:i + chunk_size])
        if i + chunk_size >= len(text):
            break
        i += chunk_size - overlap
    return chunks


class TfidfRetriever(BaseRetriever):
    docs: list[Document] = Field(default_factory=list)
    k: int = 3

    def _index(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        corpus = [d.page_content for d in self.docs]
        if not hasattr(self, "_vectorizer"):
            self._vectorizer = TfidfVectorizer(stop_words="english").fit(corpus)
            self._matrix = self._vectorizer.transform(corpus)
        return self._vectorizer, self._matrix

    def _get_relevant_documents(self, query: str, *, run_manager=None):
        from sklearn.metrics.pairwise import cosine_similarity

        vec, matrix = self._index()
        scores = cosine_similarity(vec.transform([query]), matrix)[0]
        order = scores.argsort()[::-1][: self.k]
        return [self.docs[i] for i in order if scores[i] > 0]


def build_rag_chain(llm, retriever):
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda

    def _with_context(inputs):
        docs = retriever.invoke(inputs["question"])
        context = "\n---\n".join(d.page_content for d in docs)
        return {"question": inputs["question"], "context": context}

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer using only this context:\n{context}"),
        ("human", "{question}"),
    ])
    return RunnableLambda(_with_context) | prompt | llm | StrOutputParser()


SAMPLE_DOCS = [
    Document(page_content="Photosynthesis converts sunlight, water and carbon dioxide into oxygen and glucose in plants."),
    Document(page_content="The mitochondria is the powerhouse of the cell, generating ATP through cellular respiration."),
    Document(page_content="Gravity attracts masses toward one another; on Earth it pulls objects toward the planet centre."),
]


def main():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    retriever = TfidfRetriever(docs=SAMPLE_DOCS, k=1)
    hits = retriever.invoke("How do plants make food from sunlight?")
    print("top hit:", hits[0].page_content[:60])
    chain = build_rag_chain(FakeListChatModel(responses=["Plants photosynthesize."]), retriever)
    print(chain.invoke({"question": "What is the powerhouse of the cell?"}))


if __name__ == "__main__":
    main()
