"""Lesson 02 (basic): LCEL chains — pipe composition, parallel runnables, fallbacks.

Run: PYTHONPATH=. python -m lessons.02_lcel_chains
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel


def word_count(text: str) -> int:
    return len(text.split())


def build_chain(llm):
    prompt = ChatPromptTemplate.from_messages([("human", "Summarize: {text}")])
    return prompt | llm | StrOutputParser()


def build_parallel_stats():
    return RunnableParallel(
        words=RunnableLambda(lambda d: word_count(d["text"])),
        chars=RunnableLambda(lambda d: len(d["text"])),
        upper=RunnableLambda(lambda d: d["text"].upper()),
    )


def build_with_fallback(primary, fallback):
    return primary.with_fallbacks([fallback])


def main():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    llm = FakeListChatModel(responses=["short summary"])
    print(build_chain(llm).invoke({"text": "a long piece of text to summarise here"}))
    print(build_parallel_stats().invoke({"text": "hello brave new world"}))


if __name__ == "__main__":
    main()
