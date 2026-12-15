"""Lesson 08 (advanced): streaming, batch, async — the LCEL execution modes.

Run: PYTHONPATH=. python -m lessons.08_streaming_batch
"""
import asyncio

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


def build_chain(llm):
    prompt = ChatPromptTemplate.from_messages([("human", "Explain {topic} in one line.")])
    return prompt | llm | StrOutputParser()


async def main_async():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    chain = build_chain(FakeListChatModel(responses=["one", "two"]))
    print("batch:", chain.batch([{"topic": "gravity"}, {"topic": "entropy"}]))
    chunks = []
    async for chunk in chain.astream({"topic": "gravity"}):
        chunks.append(chunk)
    print("streamed:", "".join(chunks))


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
